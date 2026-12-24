"""B15 (controller 2026-11-29): MPPI variant v3kb2 = v3kd whose GATES-mode heading term has v3b's shape
relu(|psi| - pi/2) on the straight bearing to the active gate (mppi_g39_fix.GATE_SHAPE_OF; RESULT_B14_mppi_ph_stall_diag
_20261129, RESULT_mppi_v3kg_impl_20261129). CPU only, no Isaac, development inputs only (constructed scenes; no
evaluation key).

  * every OLDER variant (mppi_g39_fix.VARIANTS at 8d393f7) is bit-identical to the tree before: journal parameter
    dicts and stamps (both vessels, both scalings) and 3-step dock / mission / goal / gates / hold rollouts (both
    vessels, frozen journal parameters, K reduced) against GOLDEN, computed on a git archive of 8d393f7 (the same
    234 entries the shelved v3kg test computed there; python -B test_mppi_v3kb2.py --dump OUT reproduces them);
  * v3kb2 == v3kd bit for bit outside gates mode (dock / mission / goal / hold); in gates mode v3kb2 == v3kd with
    heading_shape "behind"; the parameter dict but one key, the stamp but the variant name and the rule record;
  * the gates-mode cost against the closed form (zero within the beam), CUDA-graph capture rule, calm-twin identity;
  * closed loops on the nominal BlueBoat model (36 rays cast against the true pillar): pillar on the gate line, 4
    controller seeds, >= 3 / 4 pass with no astern run; gate dead astern: bow first; bow AWAY from gate 0 with the
    pillar on the line (B14's real case): c3 reverses, v3kb2 turns and goes round; 16 reach episodes with the goal
    behind (goal mode, = v3kd): 16 / 16, long astern <= 1.
Run: python -B -m pytest -p no:cacheprovider -q scripts/test_mppi_v3kb2.py   (closed loops: several minutes)
"""
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import mppi_controller as mc  # noqa: E402
import mppi_g39_fix as g39  # noqa: E402

VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
OLD_VARIANTS = ("base", "c1", "c2", "c3", "v3", "v3h", "v3c", "v3b", "v3k", "v3kn", "v3kr", "v3kd", "c3d")  # 8d393f7
MODES = ("dock", "mission", "goal", "gates", "hold")
K_TEST = 32
GOLDEN_SOURCE = "git archive 8d393f7 (scripts/mppi_controller.py, scripts/mppi_g39_fix.py before v3kb2)"
GOLDEN = {   # --dump of the pre-v3kb2 tree (8d393f7) (module docstring); sha256 of the JSON of each entry
    "params/base/blueboat_v2/journal-scaling-v1": "d265d8a98495c01a9ee14f6dfd0b7880d81d15c08438df317aba441bedb209ff",
    "params/base/blueboat_v2/journal-scaling-v2": "d265d8a98495c01a9ee14f6dfd0b7880d81d15c08438df317aba441bedb209ff",
    "params/base/wamv_vrx_v2_opt1/journal-scaling-v1": "109e343a282dcdef4e36e9bfb26e7b87e207421b401f9b73003c15b9aefb5f33",
    "params/base/wamv_vrx_v2_opt1/journal-scaling-v2": "85b395f880236a3d3c540e7556eb6ae782ab07041b4532e43f1837c94c12d760",
    "params/c1/blueboat_v2/journal-scaling-v1": "0fa21b9bd04d324707b45e2f8093941279ae15713aa1af72963493723823c907",
    "params/c1/blueboat_v2/journal-scaling-v2": "0fa21b9bd04d324707b45e2f8093941279ae15713aa1af72963493723823c907",
    "params/c1/wamv_vrx_v2_opt1/journal-scaling-v1": "3dcff8516dc94435a461c2abcd9f0b283d8a319e5bc76fe4966b6c6c2c422373",
    "params/c1/wamv_vrx_v2_opt1/journal-scaling-v2": "ce878072008a3fef1f506a0800ab74bf02751bfc4b04c92008574ed12e82a282",
    "params/c2/blueboat_v2/journal-scaling-v1": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/c2/blueboat_v2/journal-scaling-v2": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/c2/wamv_vrx_v2_opt1/journal-scaling-v1": "70b943c0bf9cec208a19f61728dd0fec3b117a5e3c89a470400b369bf00f2c26",
    "params/c2/wamv_vrx_v2_opt1/journal-scaling-v2": "640cf3c1c2c6026aac58c95f60be4048bb3c1b6eb870ad8ccacab0f33078ac74",
    "params/c3/blueboat_v2/journal-scaling-v1": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/c3/blueboat_v2/journal-scaling-v2": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/c3/wamv_vrx_v2_opt1/journal-scaling-v1": "70b943c0bf9cec208a19f61728dd0fec3b117a5e3c89a470400b369bf00f2c26",
    "params/c3/wamv_vrx_v2_opt1/journal-scaling-v2": "640cf3c1c2c6026aac58c95f60be4048bb3c1b6eb870ad8ccacab0f33078ac74",
    "params/c3d/blueboat_v2/journal-scaling-v1": "044a311184607b9405b9ad2c87cd8ac64fcdc26b1717d4c459d6badc3e2df37c",
    "params/c3d/blueboat_v2/journal-scaling-v2": "044a311184607b9405b9ad2c87cd8ac64fcdc26b1717d4c459d6badc3e2df37c",
    "params/c3d/wamv_vrx_v2_opt1/journal-scaling-v1": "52c7c3763abbffcd2377c91aa32d7e1c310e1ab169ce8bd12f75a28e2cd034b3",
    "params/c3d/wamv_vrx_v2_opt1/journal-scaling-v2": "7d0236d3d31645fa8a63cf030debc81ca99fac1035a18f2ffd4f9129d90e7ff3",
    "params/v3/blueboat_v2/journal-scaling-v1": "267f6e9aadfda66bc2c04cbc58c3ff68f9fe9374780def5912d9b9ca9ca11712",
    "params/v3/blueboat_v2/journal-scaling-v2": "267f6e9aadfda66bc2c04cbc58c3ff68f9fe9374780def5912d9b9ca9ca11712",
    "params/v3/wamv_vrx_v2_opt1/journal-scaling-v1": "499c233e3da1ecd87a49bcc1ceb7b6eb857cb5b5a00200d4fe86d3b7451f29ec",
    "params/v3/wamv_vrx_v2_opt1/journal-scaling-v2": "881837fba9e6c38871bd3a9082ac2f4e5c9fa0bbb4d4cc7de8bad3e956409a20",
    "params/v3b/blueboat_v2/journal-scaling-v1": "edd7171c5942d35679f8ecab05eeb8e7fec515780c71c82aeaf746e214b2bc9a",
    "params/v3b/blueboat_v2/journal-scaling-v2": "edd7171c5942d35679f8ecab05eeb8e7fec515780c71c82aeaf746e214b2bc9a",
    "params/v3b/wamv_vrx_v2_opt1/journal-scaling-v1": "5dc9d4a716832d05752eca7bdc9e6d73a30efbd644e6c5fa8aaa9d6950a796de",
    "params/v3b/wamv_vrx_v2_opt1/journal-scaling-v2": "e0603f60a0b12cfbf2c30c7610ce61e674360b407c224f7da0d28144d09fba86",
    "params/v3c/blueboat_v2/journal-scaling-v1": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/v3c/blueboat_v2/journal-scaling-v2": "69745a4f956b3025ee20ca7add645465bbd4d97744e7bae75e186ca7db2a93cc",
    "params/v3c/wamv_vrx_v2_opt1/journal-scaling-v1": "70b943c0bf9cec208a19f61728dd0fec3b117a5e3c89a470400b369bf00f2c26",
    "params/v3c/wamv_vrx_v2_opt1/journal-scaling-v2": "640cf3c1c2c6026aac58c95f60be4048bb3c1b6eb870ad8ccacab0f33078ac74",
    "params/v3h/blueboat_v2/journal-scaling-v1": "267f6e9aadfda66bc2c04cbc58c3ff68f9fe9374780def5912d9b9ca9ca11712",
    "params/v3h/blueboat_v2/journal-scaling-v2": "267f6e9aadfda66bc2c04cbc58c3ff68f9fe9374780def5912d9b9ca9ca11712",
    "params/v3h/wamv_vrx_v2_opt1/journal-scaling-v1": "499c233e3da1ecd87a49bcc1ceb7b6eb857cb5b5a00200d4fe86d3b7451f29ec",
    "params/v3h/wamv_vrx_v2_opt1/journal-scaling-v2": "881837fba9e6c38871bd3a9082ac2f4e5c9fa0bbb4d4cc7de8bad3e956409a20",
    "params/v3k/blueboat_v2/journal-scaling-v1": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3k/blueboat_v2/journal-scaling-v2": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3k/wamv_vrx_v2_opt1/journal-scaling-v1": "79c32c4946b84e358ac0a651e902d4b5c2561c1f9432c30c6a967eeb8197f1e8",
    "params/v3k/wamv_vrx_v2_opt1/journal-scaling-v2": "e804342153c4bd1b4876c103cbdb8966568f73064b99a74d2669fc79649031d0",
    "params/v3kd/blueboat_v2/journal-scaling-v1": "896221d5dc9a03ab00caecf9e43a516ae2caa39dc3ecd14166821903ca5a24aa",
    "params/v3kd/blueboat_v2/journal-scaling-v2": "896221d5dc9a03ab00caecf9e43a516ae2caa39dc3ecd14166821903ca5a24aa",
    "params/v3kd/wamv_vrx_v2_opt1/journal-scaling-v1": "aa873efd4f135144d30d7c1e23ea515cb4e5db86079778b4fdaa4dc6e02dfa0e",
    "params/v3kd/wamv_vrx_v2_opt1/journal-scaling-v2": "c715cde69d9b15b4c36d56ad21cc5f308257bee436657fa9f1f45ced9c444083",
    "params/v3kn/blueboat_v2/journal-scaling-v1": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3kn/blueboat_v2/journal-scaling-v2": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3kn/wamv_vrx_v2_opt1/journal-scaling-v1": "79c32c4946b84e358ac0a651e902d4b5c2561c1f9432c30c6a967eeb8197f1e8",
    "params/v3kn/wamv_vrx_v2_opt1/journal-scaling-v2": "e804342153c4bd1b4876c103cbdb8966568f73064b99a74d2669fc79649031d0",
    "params/v3kr/blueboat_v2/journal-scaling-v1": "714ac033f1c299f7ef768731a2a093b8f8c127340b3bebd5bd35c9481a841b2d",
    "params/v3kr/blueboat_v2/journal-scaling-v2": "714ac033f1c299f7ef768731a2a093b8f8c127340b3bebd5bd35c9481a841b2d",
    "params/v3kr/wamv_vrx_v2_opt1/journal-scaling-v1": "f1bb7bc99e9ff1819425531d5ff2d98091c93376f5bbf7622af6bab7fb1262c6",
    "params/v3kr/wamv_vrx_v2_opt1/journal-scaling-v2": "a6d5c81ec4506f755009e978bd64638a768d74b874760be5aa08fee90d3ebdd9",
    "rollout/base/blueboat_v2/dock": "53f6291cc50aa689fbaeb76c5a5050b57ddf198fb0736de83295e2f9a1ae8f2f",
    "rollout/base/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/base/blueboat_v2/goal": "b14c31c53f7036d773ad2eb2f6b7fa9f7a762ae63ed263bcd47e2c582b0f971c",
    "rollout/base/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/base/blueboat_v2/mission": "de176de891d8a6e35bd2ff31fde2edf24d412c9a8783e02b0873625a656a1923",
    "rollout/base/wamv_vrx_v2_opt1/dock": "1eef87813e96ce238f395be3fea59da6e966f9827ee8838259016fa69f37bc0f",
    "rollout/base/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/base/wamv_vrx_v2_opt1/goal": "e476ced7eff59ae2623af8a2ba070f99aa85429b2641392580e2c5f7bd1b41ea",
    "rollout/base/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/base/wamv_vrx_v2_opt1/mission": "35b5680efea0cc1872895ca5a8568d7900b2c65ca08d8ae57071fbcfa8309ffa",
    "rollout/c1/blueboat_v2/dock": "8eb544bd225dda0ef59fa4833b81d60e6049739c89574536bf129dfe9b7f2ac5",
    "rollout/c1/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/c1/blueboat_v2/goal": "b14c31c53f7036d773ad2eb2f6b7fa9f7a762ae63ed263bcd47e2c582b0f971c",
    "rollout/c1/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/c1/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c1/wamv_vrx_v2_opt1/dock": "99104f6d512dd21030d4d7d6a949d007d4019d58aa2dd2e839e49755223c6782",
    "rollout/c1/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/c1/wamv_vrx_v2_opt1/goal": "e476ced7eff59ae2623af8a2ba070f99aa85429b2641392580e2c5f7bd1b41ea",
    "rollout/c1/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/c1/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/c2/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/c2/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/c2/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/c2/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/c2/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c2/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/c2/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/c2/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/c2/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/c2/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/c3/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/c3/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/c3/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/c3/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/c3/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c3/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/c3/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/c3/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/c3/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/c3/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/c3d/blueboat_v2/dock": "ce28869b41dfd3938522640882268a847a6a476474a366e442a1c42455917f95",
    "rollout/c3d/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/c3d/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/c3d/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/c3d/blueboat_v2/mission": "63790f6d8d29e440dff914b0e91b556792d1cece3880f8aa95a1fae99be20112",
    "rollout/c3d/wamv_vrx_v2_opt1/dock": "74984498c5036ea97567929357c85a23bc1d9a1b9c483ab2063fc2f825526d65",
    "rollout/c3d/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/c3d/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/c3d/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/c3d/wamv_vrx_v2_opt1/mission": "7edc2c7928db5fb8438e7c64492053e75cd4b6a02e2361a0b791ac824910306b",
    "rollout/v3/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3/blueboat_v2/gates": "cbe400678f382357850c97785165f62a817221d2ed9fe7ad096bc6a8651ff982",
    "rollout/v3/blueboat_v2/goal": "e636c80a96ecb6eb8dba731abf4a29706888a157d9beb98e0619652584060984",
    "rollout/v3/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3/wamv_vrx_v2_opt1/gates": "b9a8603e0ac8fdbcfc970e56f0b0c93d9afe9873236791d5f9381b82f0d1ebaf",
    "rollout/v3/wamv_vrx_v2_opt1/goal": "f0dc068038e6824b8b58ba686cd006de3408f0d14794fc07f09a3bebafe149fc",
    "rollout/v3/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3b/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3b/blueboat_v2/gates": "046411f8f7b832050fdc20036bca652185ae1ef04a45f5db7748f942fd3ea484",
    "rollout/v3b/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/v3b/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3b/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3b/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3b/wamv_vrx_v2_opt1/gates": "253a347959a8e0957068a4b6bb8f6f98cc5024bf86f9b4a87ca0b743b568ecbb",
    "rollout/v3b/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/v3b/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3b/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3c/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3c/blueboat_v2/gates": "00832b7bc0cdb4ebe20276d854b0b80c2f83cd971de99fefd7faf6c6a48230bd",
    "rollout/v3c/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/v3c/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3c/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3c/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3c/wamv_vrx_v2_opt1/gates": "c4af939ac1176cf4dc4d60abb7dab62055dcad74a23165995c744685bd270c29",
    "rollout/v3c/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/v3c/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3c/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3h/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3h/blueboat_v2/gates": "cbe400678f382357850c97785165f62a817221d2ed9fe7ad096bc6a8651ff982",
    "rollout/v3h/blueboat_v2/goal": "e636c80a96ecb6eb8dba731abf4a29706888a157d9beb98e0619652584060984",
    "rollout/v3h/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3h/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3h/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3h/wamv_vrx_v2_opt1/gates": "b9a8603e0ac8fdbcfc970e56f0b0c93d9afe9873236791d5f9381b82f0d1ebaf",
    "rollout/v3h/wamv_vrx_v2_opt1/goal": "f0dc068038e6824b8b58ba686cd006de3408f0d14794fc07f09a3bebafe149fc",
    "rollout/v3h/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3h/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3k/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3k/blueboat_v2/gates": "d14957f86ea2a31b4bf73d6bdeae1e9d003767e2c4cccbab83f5bad14656d05d",
    "rollout/v3k/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/v3k/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3k/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3k/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3k/wamv_vrx_v2_opt1/gates": "9b9b5e0bc204d1f834353f016a22e9394588dcb9c6b5b79b9395a25b2b09cd86",
    "rollout/v3k/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/v3k/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3k/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3kd/blueboat_v2/dock": "ce28869b41dfd3938522640882268a847a6a476474a366e442a1c42455917f95",
    "rollout/v3kd/blueboat_v2/gates": "d14957f86ea2a31b4bf73d6bdeae1e9d003767e2c4cccbab83f5bad14656d05d",
    "rollout/v3kd/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/v3kd/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3kd/blueboat_v2/mission": "63790f6d8d29e440dff914b0e91b556792d1cece3880f8aa95a1fae99be20112",
    "rollout/v3kd/wamv_vrx_v2_opt1/dock": "74984498c5036ea97567929357c85a23bc1d9a1b9c483ab2063fc2f825526d65",
    "rollout/v3kd/wamv_vrx_v2_opt1/gates": "9b9b5e0bc204d1f834353f016a22e9394588dcb9c6b5b79b9395a25b2b09cd86",
    "rollout/v3kd/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/v3kd/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3kd/wamv_vrx_v2_opt1/mission": "7edc2c7928db5fb8438e7c64492053e75cd4b6a02e2361a0b791ac824910306b",
    "rollout/v3kn/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3kn/blueboat_v2/gates": "d14957f86ea2a31b4bf73d6bdeae1e9d003767e2c4cccbab83f5bad14656d05d",
    "rollout/v3kn/blueboat_v2/goal": "c3468b4fa8909c55e9ed932783860d378e9738889b840d6c723d18a39ec503db",
    "rollout/v3kn/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3kn/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3kn/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3kn/wamv_vrx_v2_opt1/gates": "9b9b5e0bc204d1f834353f016a22e9394588dcb9c6b5b79b9395a25b2b09cd86",
    "rollout/v3kn/wamv_vrx_v2_opt1/goal": "3674e6ad482ab0a27c175de157647b059234692b77ffe77497fbad9d479c96a5",
    "rollout/v3kn/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3kn/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3kr/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3kr/blueboat_v2/gates": "d14957f86ea2a31b4bf73d6bdeae1e9d003767e2c4cccbab83f5bad14656d05d",
    "rollout/v3kr/blueboat_v2/goal": "d6e209a0e0084c46a472186eef4c312ed56deed5a49c92220a8adce13eb8ded2",
    "rollout/v3kr/blueboat_v2/hold": "c5c6268ee2550c46787420c92624ed286c9aa7375f89746f9a51630497a664dd",
    "rollout/v3kr/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3kr/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3kr/wamv_vrx_v2_opt1/gates": "9b9b5e0bc204d1f834353f016a22e9394588dcb9c6b5b79b9395a25b2b09cd86",
    "rollout/v3kr/wamv_vrx_v2_opt1/goal": "2110b5ee9e992a499c0596391bf9cf913c310abd9893d2116541ed17d30cb603",
    "rollout/v3kr/wamv_vrx_v2_opt1/hold": "142d351fcd2d89e044bd0d9948945edf8cba065b682aa9c3b0753d6137a99e85",
    "rollout/v3kr/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "stamp/base/blueboat_v2/journal-scaling-v1": "de2a71bb41736459cfe5a0e541200af72ac849a3f83be98404b32d1ba9ddc840",
    "stamp/base/blueboat_v2/journal-scaling-v2": "279e47663945535768cc058ffc9557a0a9867d4f0d23825aeae8a3161272a276",
    "stamp/base/wamv_vrx_v2_opt1/journal-scaling-v1": "b21d07b2f9cf555fd770ecc9daa0cea7b5d85d7f825692df8981ec581511a376",
    "stamp/base/wamv_vrx_v2_opt1/journal-scaling-v2": "a812d529fa15ec726bf9f3304dd43d1e6386d4625f5cc08d97530e47c1b833cf",
    "stamp/c1/blueboat_v2/journal-scaling-v1": "d4055d63e11f3701a24ca9a591b5fb801ec22eca7d24a48dae36707592755eb8",
    "stamp/c1/blueboat_v2/journal-scaling-v2": "413ba172bca8a41437c19a42d63366ba48c6dc54bcb593709e489997962271e4",
    "stamp/c1/wamv_vrx_v2_opt1/journal-scaling-v1": "dea562048bd218fc56a47cac7073eaf9655950193d7d52a1cb3b311eb88fcc34",
    "stamp/c1/wamv_vrx_v2_opt1/journal-scaling-v2": "0b43c31a87818075bfb17f2fb9e676c9403738f3567db3f5193aad211abf7fd8",
    "stamp/c2/blueboat_v2/journal-scaling-v1": "37dc4f2ce43c2e313f87faa1c860884fff227cdd1d513e61846a24001229c948",
    "stamp/c2/blueboat_v2/journal-scaling-v2": "4402f62c44eaf684db4fcbe7b2877912990f33dcfbfbc087c89ecfb6261ab45f",
    "stamp/c2/wamv_vrx_v2_opt1/journal-scaling-v1": "aa78d2b5a60b0770eac989df5563c771bb72ff1a0e58189e4fa5e28a7268b902",
    "stamp/c2/wamv_vrx_v2_opt1/journal-scaling-v2": "e66e592dc6a397232d3fd1a9d31ebc317c46e3ec6db81be469be004a102ce5b0",
    "stamp/c3/blueboat_v2/journal-scaling-v1": "45f9627fed433f12786d0a03970e369efb007fa6445fec8805b75bf878ba279a",
    "stamp/c3/blueboat_v2/journal-scaling-v2": "748b901a21bb7a10ed86d35e55519f1f1891a1500e4c15112aad4f333ffed117",
    "stamp/c3/wamv_vrx_v2_opt1/journal-scaling-v1": "326f0678fff0ac1b9715696aa04b0f78ce438368c8372ce88836145de01cc58a",
    "stamp/c3/wamv_vrx_v2_opt1/journal-scaling-v2": "0637db249b9a6cc7b522978c33df0f3545bcfc85cef58b7a5951a5cd29ca0fb6",
    "stamp/c3d/blueboat_v2/journal-scaling-v1": "658dc1e0505f32fadd51c0a7c37cf43b5189312f4774a9a19712c55154d73e41",
    "stamp/c3d/blueboat_v2/journal-scaling-v2": "12db53848a487f65ffaf9da448e3b23f1d358a158349ca0956d132a5fd75b194",
    "stamp/c3d/wamv_vrx_v2_opt1/journal-scaling-v1": "25c3f58dfec1109d713212e6920d85008f660b93b00c594d52af08814fe7aab8",
    "stamp/c3d/wamv_vrx_v2_opt1/journal-scaling-v2": "0ac6d378c1ddb1a643419da958ee810d8d38dd66d6d1347162a4f45c847fe29f",
    "stamp/v3/blueboat_v2/journal-scaling-v1": "fbeae138eb908f17d21aa0d43a76992091676d35f8bf36c8fc8de6a9b6424a6a",
    "stamp/v3/blueboat_v2/journal-scaling-v2": "c7b2a9cda506730f57648a7eb81ca91826aef555baeecbc36c89e4b4e8e1865c",
    "stamp/v3/wamv_vrx_v2_opt1/journal-scaling-v1": "e78990b5a747aa27b9cf9da94f04852017516349fa049c048a0f28ac13bc55bf",
    "stamp/v3/wamv_vrx_v2_opt1/journal-scaling-v2": "c88029772af95007171b387ab8e2f376a9a37c7b51fab8ba47c13f6ede812154",
    "stamp/v3b/blueboat_v2/journal-scaling-v1": "d7481699327a93df7158ec03ac9f7ee0067ba8dc214183bdb6385daa18d3a2ef",
    "stamp/v3b/blueboat_v2/journal-scaling-v2": "2e7d1d0a54ca428bc4eb7faa686b859944e5cbec63bd6a89f485dd33abd430dd",
    "stamp/v3b/wamv_vrx_v2_opt1/journal-scaling-v1": "bbd9b16aeff3b10bdf670120001c441258b06518f5ec025590106cb08c663b3d",
    "stamp/v3b/wamv_vrx_v2_opt1/journal-scaling-v2": "e11e78dbdd2877b97da9970bbf4f407d431dee44d527c7d67268fb15ba4e67da",
    "stamp/v3c/blueboat_v2/journal-scaling-v1": "06c9c2f8bdfce4e5d1e2d41035b67668cc6ee8f0ee677653c639880f22a747b7",
    "stamp/v3c/blueboat_v2/journal-scaling-v2": "21e6cf1ca9f607e552c7bfa697d1a0140ead2c47d816ed4e308ab7aedd278bbf",
    "stamp/v3c/wamv_vrx_v2_opt1/journal-scaling-v1": "3bce1a6b31d1a9b04153d2edbab711ad048f35e3559291d527a62e66117c0cc7",
    "stamp/v3c/wamv_vrx_v2_opt1/journal-scaling-v2": "d8077bc00fd9eca204c6f00d16b065a3d9af9ae215881aecd274a3a21800a20e",
    "stamp/v3h/blueboat_v2/journal-scaling-v1": "469ce31ac5d70ec8d73b4414fed819b1c11c39c9a777d0233d9cfffb10ad9052",
    "stamp/v3h/blueboat_v2/journal-scaling-v2": "e4fc6cb5a53009afcb5e7491968a4cb50d437ab931686bc46a269261a08444ab",
    "stamp/v3h/wamv_vrx_v2_opt1/journal-scaling-v1": "3e0f1703535cfbd02a0d8cc66e905a6415b575cba81f763bee8e55566c82b381",
    "stamp/v3h/wamv_vrx_v2_opt1/journal-scaling-v2": "85de3f767565cfd7c84384765de06eb39689f152585eef0b1dfdf128111d3cc8",
    "stamp/v3k/blueboat_v2/journal-scaling-v1": "d2191e27c28f72d601a8d2ca0349b7f4b802b9f97e9c9dfadd0de3a7adb0a2a8",
    "stamp/v3k/blueboat_v2/journal-scaling-v2": "57569fd92075b16d047ad2e092ba431716b63ee7fe2204f99a231c4670fdd2c1",
    "stamp/v3k/wamv_vrx_v2_opt1/journal-scaling-v1": "c8bb4152246b03c84417e57485bb5da1d38d0ce8813af87beb3f0195a559392c",
    "stamp/v3k/wamv_vrx_v2_opt1/journal-scaling-v2": "a5d0b39d77edce9deca8be48498ca3926fae75d8612b4ab8b8bda64df5469aeb",
    "stamp/v3kd/blueboat_v2/journal-scaling-v1": "87f88232d47511ad962dd98abf50b4aaa054b7cb5b324f31f3a59bbbd7a1a9bf",
    "stamp/v3kd/blueboat_v2/journal-scaling-v2": "347e558ec22e499f23c9399744ff82edeb004916a11a7a46848d5682dfd7267f",
    "stamp/v3kd/wamv_vrx_v2_opt1/journal-scaling-v1": "5ffa4088a3a1e3d9825cd1009e3d63e034b3b23d599b8b0969a7d0e1d43ab628",
    "stamp/v3kd/wamv_vrx_v2_opt1/journal-scaling-v2": "3772bb349c4926fd1a297c3105dd0b49cf829b294d36401b6a08599180e6975e",
    "stamp/v3kn/blueboat_v2/journal-scaling-v1": "d36dcb615f1b41dc12324239c2e73d3ee4c172bf4559485852f25ba6c15011ed",
    "stamp/v3kn/blueboat_v2/journal-scaling-v2": "e59073a1d76df94090997267fb7ffaa55533367a428ca0387a2e174932b21388",
    "stamp/v3kn/wamv_vrx_v2_opt1/journal-scaling-v1": "eb215c87cbd7da718908770c4427b616bf30bba1db95898485e5ec45a8491bb1",
    "stamp/v3kn/wamv_vrx_v2_opt1/journal-scaling-v2": "9d9cd8537610ffdc6aaa7faace395f5db28812c0c554b9ea4f5478f6d5fae29e",
    "stamp/v3kr/blueboat_v2/journal-scaling-v1": "10f2d334f54359e041048a1203607a61324b5e6c9e8d037343f245b713962ccd",
    "stamp/v3kr/blueboat_v2/journal-scaling-v2": "9eba58246e43a74dc3d2b56519bc398150a82930f16c63ac66fd6c7041ba4a6b",
    "stamp/v3kr/wamv_vrx_v2_opt1/journal-scaling-v1": "745b34fd4e0bd8b124dd54592e2f3ecc5e4091f52395b665910fbd48ac58e6c6",
    "stamp/v3kr/wamv_vrx_v2_opt1/journal-scaling-v2": "e3718de9511851452dc24cf123eeb2e33cf093b16d7595c4f75a52c35beabe9c",
}


@contextmanager
def _variant(name):
    old = os.environ.get(g39.VARIANT_ENV)
    os.environ[g39.VARIANT_ENV] = name
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(g39.VARIANT_ENV, None)
        else:
            os.environ[g39.VARIANT_ENV] = old


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("ascii")).hexdigest()


def _inputs(vessel):
    """Two envs, lengths x the vessel's length scale. dock / goal: one berth target; mission: two gates + berth;
    gates: a 3-gate chain along -x with a pillar on the first leg, row 0 on gate 0, row 1 on gate 1; hold: a point
    near each boat. Obstacles: one berth side wall + one pillar (both rows)."""
    s = mc.vessel_length_scale(vessel)
    berth = [2.0 * s, 0.3 * s]
    gate0 = [-20.0 * s, 0.0]
    targets_dock = torch.tensor([[berth], [berth]])
    targets_mission = torch.tensor([[gate0, [-30.0 * s, 0.0], berth], [gate0, [-30.0 * s, 0.0], berth]])
    chain = [[-16.0 * s, 0.0], [-32.0 * s, 4.0 * s], [-48.0 * s, 0.0]]
    targets_gates = torch.tensor([chain, chain])
    targets_hold = torch.tensor([[[1.0 * s, 0.5 * s]], [[0.6 * s, 0.0]]])
    normals = torch.tensor([[[-1.0, 0.0], [-1.0, 0.0]], [[-1.0, 0.0], [-1.0, 0.0]]])
    state = torch.tensor([[0.0, 0.0, 0.1, 1.0, 0.05, 0.02], [0.4 * s, 0.1 * s, 0.05, 1.0, 0.0, 0.0]])
    ts = torch.arange(-3.0, 3.0, 0.25)
    wall = torch.stack((2.0 * s + 0.5 * s * ts / 3.0, torch.full_like(ts, 1.6 * s)), -1)       # one berth side wall
    pillar = torch.tensor([[-8.0 * s, 0.2 * s]])
    one = torch.cat((wall, pillar), 0)
    centers = torch.stack((one, one), 0).float()
    radii = torch.cat((torch.full((len(ts),), 0.125 * s), torch.tensor([1.0 * s])))[None].expand(2, -1).contiguous()
    active = torch.ones((2, len(ts) + 1), dtype=torch.bool)
    n = g39.GRID_CELLS
    cell = 0.25 * s
    origin = torch.tensor([[-20.0 * s, -20.0 * s], [-20.0 * s, -20.0 * s]])
    gx = origin[0, 0] + cell * torch.arange(n, dtype=torch.float32)
    gy = origin[0, 1] + cell * torch.arange(n, dtype=torch.float32)
    Y, X = torch.meshgrid(gy, gx, indexing="ij")
    field = torch.sqrt((X - berth[0]) ** 2 + (Y - berth[1]) ** 2).reshape(1, -1).expand(2, -1).contiguous()
    # gates-mode raster of v3kg: distance to gate 0's capture disc bent round the pillar (a smooth stand-in)
    g0 = torch.tensor(chain[0])
    bend = 3.0 * s * torch.exp(-((X + 8.0 * s) ** 2 + (Y - 0.2 * s) ** 2) / (2.0 * (2.0 * s) ** 2))
    gate_field = (torch.sqrt((X - g0[0]) ** 2 + (Y - g0[1]) ** 2) - 2.0 * s).clamp_min(0.0) + bend
    gate_field = gate_field.reshape(1, -1).expand(2, -1).contiguous()
    dock_heading = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    return {"s": s, "targets_dock": targets_dock, "targets_mission": targets_mission, "normals": normals,
            "targets_gates": targets_gates, "targets_hold": targets_hold, "gate_field": gate_field,
            "state": state, "centers": centers, "radii": radii, "active": active, "field": field, "origin": origin,
            "cell": torch.tensor([cell, cell]), "dock_heading": dock_heading}


def _make_controller(params, vessel, mode, x, gate_index=(0, 0)):
    dyn = mc.VesselDynamicsV2(vessel)
    p = replace(params, K=K_TEST)
    ctrl = mc.MPPIController(2, "cpu", params=p, dynamics=dyn)
    if p.geodesic_potential:
        ctrl.set_potential(x["field"], x["origin"], x["cell"], torch.tensor([True, True]))
    if p.heading_reference:
        ctrl.set_heading_reference(torch.tensor([[0.6, 0.8], [1.0, 0.0]]), torch.tensor([True, False]))
    return dyn, ctrl


def _kwargs(mode, x):
    kw = dict(goal_radius=2.5 * x["s"] if mode in ("dock", "mission") else 2.0 * x["s"], mode=mode,
              obstacle_centers=x["centers"], obstacle_radii=x["radii"], obstacle_active=x["active"])
    if mode == "dock":
        kw.update(targets=x["targets_dock"], dock_heading=x["dock_heading"])
    elif mode == "mission":
        kw.update(targets=x["targets_mission"], dock_heading=x["dock_heading"], gate_normals=x["normals"],
                  active_index=torch.tensor([0, 2]))
    elif mode == "gates":
        kw.update(targets=x["targets_gates"], active_index=torch.tensor([0, 1]))
    elif mode == "hold":
        kw.update(targets=x["targets_hold"])
    else:
        kw.update(targets=x["targets_dock"])
    return kw


def rollout_hex(params, vessel, mode, gate_index=(0, 0)):
    """3 control steps of ``mode`` from the same inputs: [action surge, action yaw, cost_min] per env and step."""
    x = _inputs(vessel)
    dyn, ctrl = _make_controller(params, vessel, mode, x, gate_index)
    st = x["state"].clone()
    out = []
    for _ in range(3):
        a, info = ctrl.rollout(st, **_kwargs(mode, x))
        for row in range(2):
            out += [float(a[row, 0]).hex(), float(a[row, 1]).hex(), float(info["cost_min"][row]).hex()]
        st = dyn.step(st, a)
    return out


def golden_table(variants=OLD_VARIANTS):
    out = {}
    for variant in variants:
        with _variant(variant):
            for vessel in VESSELS:
                for scaling in mc.JOURNAL_SCALINGS:
                    p, stamp = mc.journal_mppi_params(vessel, mc.MPPIParams(), scaling=scaling)
                    out["params/%s/%s/%s" % (variant, vessel, scaling)] = _sha(p.as_dict())
                    out["stamp/%s/%s/%s" % (variant, vessel, scaling)] = _sha(stamp)
                p, _ = mc.journal_mppi_params(vessel, mc.MPPIParams())
                for mode in MODES:
                    out["rollout/%s/%s/%s" % (variant, vessel, mode)] = _sha(rollout_hex(p, vessel, mode))
    return out




def _cast(pos, yaw, pillars, rays=36, rmax=30.0):
    ang = yaw + np.arange(rays) * (2.0 * math.pi / rays)
    d = np.stack((np.cos(ang), np.sin(ang)), -1)
    out = np.full(rays, rmax)
    for cx, cy, r in pillars:
        rel = np.array([cx, cy]) - pos
        b = d @ rel
        c = rel @ rel - r * r
        disc = b * b - c
        t = np.where(disc >= 0.0, b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
        t = np.where(t > 0.0, t, np.inf)
        out = np.minimum(out, t)
    return out



# ------------------------------------------------------------------------------------------------ unit tests --
def test_older_variants_bit_identical_to_the_tree_before_v3kb2():
    assert GOLDEN, "golden values not embedded"
    assert golden_table() == GOLDEN


def test_flags_params_and_stamp():
    assert g39.VARIANTS[:len(OLD_VARIANTS)] == OLD_VARIANTS and g39.VARIANTS[-1] == "v3kb2"
    assert g39.RELEASE_VARIANT == "c3"
    assert g39.variant_flags("v3kb2") == dict(g39.variant_flags("v3kd"), gate_heading_shape="behind")
    for v in OLD_VARIANTS:
        assert "gate_heading_shape" not in g39.variant_flags(v)
    for vessel in VESSELS:
        for scaling in mc.JOURNAL_SCALINGS:
            with _variant("v3kd"):
                pd, sd = mc.journal_mppi_params(vessel, mc.MPPIParams(), scaling=scaling)
            with _variant("v3kb2"):
                pb, sb = mc.journal_mppi_params(vessel, mc.MPPIParams(), scaling=scaling)
            dd, db = pd.as_dict(), pb.as_dict()
            assert {k: v for k, v in db.items() if k != "gate_heading_shape"} == dd
            assert db["gate_heading_shape"] == "behind" and pb.heading_shape == "turnloss"
            t = mc.mppi_v3_heading_terms(mc.VesselDynamicsV2(vessel))
            assert pb.w_heading_m_per_rad == t["w_heading_m_per_rad"] and pb.heading_gate_m == t["heading_gate_m"]
            assert sb["g39_variant"] == "v3kb2" and sd["g39_variant"] == "v3kd"
            assert {k: v for k, v in sb.items() if k not in ("g39_variant", "gate_heading_shape")} == \
                {k: v for k, v in sd.items() if k != "g39_variant"}
            assert sb["gate_heading_shape"] == {"shape": "behind", "built_on": "v3kd", "modes": ["gates"]}
            assert "gate_heading_shape" not in sd


def test_validate():
    import pytest
    with _variant("v3kb2"):
        p, _ = mc.journal_mppi_params("blueboat_v2")
    with pytest.raises(ValueError):
        replace(p, gate_heading_shape="cos").validate()
    with pytest.raises(ValueError):
        replace(p, w_heading_m_per_rad=0.0, heading_gate_m=0.0, heading_shape="").validate()


def test_v3kb2_equals_v3kd_outside_gates_mode():
    for vessel in VESSELS:
        with _variant("v3kd"):
            pd, _ = mc.journal_mppi_params(vessel)
        with _variant("v3kb2"):
            pb, _ = mc.journal_mppi_params(vessel)
        for mode in ("dock", "mission", "goal", "hold"):
            assert rollout_hex(pb, vessel, mode) == rollout_hex(pd, vessel, mode), (vessel, mode)
        # gates: exactly v3kd with heading_shape "behind" (= v3b's shape on v3kd's weights), not v3kd itself
        assert rollout_hex(pb, vessel, "gates") == rollout_hex(
            replace(pd, heading_shape="behind"), vessel, "gates"), vessel
        assert rollout_hex(pb, vessel, "gates") != rollout_hex(pd, vessel, "gates"), vessel


def test_gates_shape_against_the_rollout():
    """One-step horizon from rest, gates mode, one gate 30 m ahead (fade 1): the cost spread between two bow errors is
    w (1 + w_terminal) (relu(psi - pi/2) - 0) for v3kb2; zero within the beam."""
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    with _variant("v3kb2"):
        p, _ = mc.journal_mppi_params("blueboat_v2")
    p = replace(p, H=1, K=2, sigma=(1.0e-6, 1.0e-6), w_effort=0.0)
    costs = {}
    for psi_deg in (0.0, 30.0, 80.0, 100.0, 170.0):
        ctrl = mc.MPPIController(1, params=p, dynamics=dyn)
        st = torch.tensor([[0.0, 0.0, math.radians(psi_deg), 0.0, 0.0, 0.0]])
        _, info = ctrl.rollout(st, targets=torch.tensor([[[30.0, 0.0], [60.0, 0.0]]]), active_index=torch.tensor([0]),
                               goal_radius=2.0, mode="gates")
        costs[psi_deg] = float(info["cost_min"][0])
    assert costs[30.0] == costs[0.0] and costs[80.0] == costs[0.0]
    for psi_deg in (100.0, 170.0):
        want = p.w_heading_m_per_rad * (1.0 + p.w_terminal) * (math.radians(psi_deg) - 0.5 * math.pi)
        assert abs((costs[psi_deg] - costs[0.0]) - want) < 2e-3 * max(1.0, want), (psi_deg, costs)


def test_graph_capture_bitwise_gates_and_goal():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tests_g9"))
    import g9_fixtures as fx
    from test_g9_heading_capture import CaptureGuardBackend
    for vessel in VESSELS:
        with _variant("v3kb2"):
            dynamics, params = fx.frozen(vessel, K=16, H=6)
        assert params.gate_heading_shape == "behind"
        for mode in ("gates", "goal"):
            eager, inner = fx.controllers(2, params, dynamics)
            graph = mc.CudaGraphMPPI(inner, backend=CaptureGuardBackend())
            fx.run_side_by_side(eager, graph, mode, 6, 2, scale=mc.vessel_length_scale(vessel),
                                resets=((3, [False, True], None),))
            assert graph.captured_graphs == 1 and graph.recaptures == 0, (vessel, mode)


def test_calm_twin_identity_names_the_variant():
    import argparse
    import eval_mppi
    from eval_protocol import controller_identity
    args = argparse.Namespace(**{name: 1 for name in eval_mppi.MPPI_TWIN_OPTION_NAMES})
    ids = {}
    for variant in ("c3", "v3kd", "v3kb2"):
        with _variant(variant):
            opts = eval_mppi.mppi_twin_options(args)
            assert opts["mppi_variant"] == variant
            assert {k: v for k, v in opts.items() if k != "mppi_variant"} == {n: 1 for n in eval_mppi.MPPI_TWIN_OPTION_NAMES}
            ids[variant] = controller_identity("mppi", "eval_mppi.py", opts)["sha256"]
    assert len(set(ids.values())) == 3


# ------------------------------------------------------------------------------------- closed loops (toys) --
ASTERN_FRAC = 0.03                  # benchmark astern rule (B01): u < -0.03 U_fwd
LONG_ASTERN_S = {"blueboat_v2": 3.0, "wamv_vrx_v2_opt1": 7.0}   # queue rule (bwave_queue ASTERN_N_S)


def toy_run(variant, *, vessel="blueboat_v2", mode="gates", start=(0.0, 0.0, 0.0), pillars=((10.0, 0.0, 1.0),),
            gates=((16.0, 0.0), (32.0, 0.0)), goal=(20.0, 0.0), seconds=40.0, stop_at_gate=None, seed=0,
            dump_at_s=None):
    """Nominal-model closed loop of the evaluator's pipeline (lengths in reference metres x s): 36 rays cast against
    the true pillars (range 30 s), journal_controllers.ray_obstacles discs, the variant's journal parameters; gates
    mode: gate advance inside the gate radius 2 s, no guide (as eval_mppi); goal mode: the evaluator's GeodesicGuide
    (variant field rule / connected scan), success inside the goal radius 2 s. Astern = u < -0.03 U (benchmark rule).
    dump_at_s: also return the controller / state / inputs at that time (cost decomposition of a park)."""
    import journal_controllers as jc
    s = mc.vessel_length_scale(vessel)
    rmax, radius = 30.0 * s, 2.0 * s
    pill = [(cx * s, cy * s, r * s) for cx, cy, r in pillars]
    with _variant(variant):
        p, stamp = mc.journal_mppi_params(vessel, mc.MPPIParams(seed=int(seed)))
        flags = g39.variant_flags(variant)
    dyn = mc.VesselDynamicsV2(vessel)
    ctrl = mc.MPPIController(1, "cpu", params=p, dynamics=dyn)
    guide = None
    if mode == "goal" and p.geodesic_potential:     # eval_mppi.build_mppi_setup: goal / dock only
        guide = g39.GeodesicGuide(1, vessel=vessel, ray_max_range_m=rmax, field_rule=flags["field_rule"] or "capsule",
                                  connect_scan=bool(flags.get("connect_scan", False)))
    u_ref = float(dyn.terminal_speed_forward())
    dt = dyn.control_dt_s
    if mode == "gates":
        targets = torch.tensor([[[gx * s, gy * s] for gx, gy in gates]], dtype=torch.float32)
    else:
        targets = torch.tensor([[[goal[0] * s, goal[1] * s]]], dtype=torch.float32)
    st = torch.tensor([[start[0] * s, start[1] * s, math.radians(start[2]), 0.0, 0.0, 0.0]])
    pc = torch.tensor([[[c[0], c[1]] for c in pill]], dtype=torch.float32)
    pr = torch.tensor([[c[2] for c in pill]], dtype=torch.float32)
    idx, run, longest, astern_2s, minclr, t_gate, contact, dump = 0, 0, 0, 0, math.inf, [], False, None
    for k in range(int(round(seconds / dt))):
        rays = torch.tensor(_cast(st[0, :2].double().numpy(), float(st[0, 2]), pill, rmax=rmax),
                            dtype=torch.float32)[None]
        centers, radii, active = jc.ray_obstacles(st[:, :2], st[:, 2], rays, rmax)
        if mode == "gates":
            kw = dict(targets=targets, active_index=torch.tensor([idx]), goal_radius=radius, mode="gates")
        else:
            kw = dict(targets=targets, goal_radius=radius, mode="goal")
            if guide is not None:
                guide.observe(st[:, :2], st[:, 2], rays, targets[:, 0, :])
                guide.apply(ctrl)
        kw.update(obstacle_centers=centers, obstacle_radii=radii, obstacle_active=active)
        if dump_at_s is not None and dump is None and (k + 1) * dt >= dump_at_s:
            dump = {"state": st.clone(), "kwargs": kw, "U": ctrl.U.clone(), "control_steps": list(ctrl.control_steps),
                    "params": p, "dynamics": dyn}
        a, _ = ctrl.rollout(st, **kw)
        st = dyn.step(st, a)
        clr = float(dyn.hull_clearance(st[:, None, :2], st[:, None, 2], pc, pr).amin())
        minclr = min(minclr, clr)
        contact = contact or clr < 0.0
        back = float(st[0, 3]) < -ASTERN_FRAC * u_ref
        run = run + 1 if back else 0
        longest = max(longest, run)
        if k < int(round(2.0 / dt)):
            astern_2s += back
        if float(torch.linalg.vector_norm(st[0, :2] - targets[0, idx])) <= radius:
            t_gate.append(round((k + 1) * dt, 3))
            idx += 1
            if idx == targets.shape[1] or (stop_at_gate is not None and idx > stop_at_gate):
                break
    out = {"variant": variant, "vessel": vessel, "mode": mode, "seed": seed, "gates": idx, "gate_times_s": t_gate,
           "t_end_s": round((k + 1) * dt, 3), "longest_astern_s": round(longest * dt, 3),
           "long_astern": longest * dt > LONG_ASTERN_S[vessel], "astern_first_2s_s": round(astern_2s * dt, 3),
           "min_clearance_m": round(minclr, 3), "contact": contact,
           "final_xy": [round(float(st[0, 0]), 2), round(float(st[0, 1]), 2)],
           "yaw_change_deg": round(math.degrees(math.atan2(math.sin(float(st[0, 2]) - math.radians(start[2])),
                                                           math.cos(float(st[0, 2]) - math.radians(start[2])))), 1),
           "g39_variant": stamp["g39_variant"]}
    if dump_at_s is not None:
        out["_dump"] = dump
    return out


PILLAR = ((9.7, 0.0, 1.0),)          # B14 e002 geometry: pillar r 1.0 on the gate line 9.7 m out, gate 0 at 16 m


def _passed(r):
    return r["gates"] >= 1 and not r["contact"] and r["longest_astern_s"] <= 1.0


def test_pillar_on_the_gate_line_four_seeds():
    """Declared before the run: v3kb2 passes gate 0 within 40 s with no contact and no astern run longer than 1.0 s in
    >= 3 of 4 controller seeds (start facing gate 0)."""
    runs = [toy_run("v3kb2", pillars=PILLAR, stop_at_gate=0, seconds=40.0, seed=s) for s in range(4)]
    print(json.dumps(runs))
    assert sum(_passed(r) for r in runs) >= 3, runs


def test_gate_dead_astern_turns_bow_first():
    """Open water, gate 0 20 m dead astern (beyond the full-fade distance U pi / r): v3kb2 turns bow first (astern
    <= 0.75 s in the first 2 s, bow swung > 1 rad); c3 reverses (> 1.67 s)."""
    far = ((60.0, 60.0, 0.5),)
    c = toy_run("c3", pillars=far, gates=((-20.0, 0.0),), seconds=2.0)
    b = toy_run("v3kb2", pillars=far, gates=((-20.0, 0.0),), seconds=2.0)
    print(json.dumps(c), json.dumps(b))
    assert c["astern_first_2s_s"] > 1.67, c
    assert b["astern_first_2s_s"] <= 0.75 and abs(b["yaw_change_deg"]) > math.degrees(1.0), b


def test_bow_away_from_gate_with_a_pillar_on_the_line():
    """B14's real case: start with the bow AWAY from gate 0 (yaw 180 deg), pillar on the gate line: c3 reverses (a long
    astern run, > 3 s), v3kb2 turns and goes round (gate 0 within 40 s, no contact, longest astern <= 1.0 s)."""
    c = toy_run("c3", start=(0.0, 0.0, 180.0), pillars=PILLAR, stop_at_gate=0, seconds=40.0)
    b = toy_run("v3kb2", start=(0.0, 0.0, 180.0), pillars=PILLAR, stop_at_gate=0, seconds=40.0)
    print(json.dumps(c), json.dumps(b))
    assert c["long_astern"], c
    assert _passed(b), b


GOAL_BEHIND_DEG = tuple(180.0 + d for d in (-22.5, -19.5, -16.5, -13.5, -10.5, -7.5, -4.5, -1.5,
                                            1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5))   # 16 bearings 157.5-202.5


def goal_behind_cell(variant, vessel="blueboat_v2", seconds=40.0):
    """16 reach episodes with the goal behind (start yaw 0, goal 20 m at bearing GOAL_BEHIND_DEG), open water, one
    controller seed per episode (= episode index): the CPU stand-in for a reach cell whose 16 episodes are all behind."""
    out = []
    for i, b in enumerate(GOAL_BEHIND_DEG):
        g = (20.0 * math.cos(math.radians(b)), 20.0 * math.sin(math.radians(b)))
        out.append(toy_run(variant, vessel=vessel, mode="goal", pillars=((80.0, 80.0, 0.5),), goal=g,
                           seconds=seconds, stop_at_gate=0, seed=i))
    return out


def test_goal_behind_sixteen_episodes():
    """Declared before the run (goal mode: v3kb2 = v3kd bit for bit): 16 / 16 reach the goal within 40 s, long
    astern (> 3 s, benchmark rule) <= 1 / 16, no contact."""
    runs = goal_behind_cell("v3kb2")
    print(json.dumps(runs))
    assert sum(r["gates"] >= 1 and not r["contact"] for r in runs) == 16, runs
    assert sum(r["long_astern"] for r in runs) <= 1, runs


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--dump":
        table = golden_table()
        with open(sys.argv[2], "x", encoding="ascii") as fh:
            json.dump(table, fh, indent=1, sort_keys=True)
        print("DUMP %d entries -> %s" % (len(table), sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--toy-file":
        for spec in sys.argv[2:]:
            kwargs = json.loads(Path(spec).read_text(encoding="ascii"))
            name = kwargs.pop("variant")
            if kwargs.pop("goal_behind_cell", False):
                print(json.dumps({"spec": {"variant": name, "goal_behind_cell": True, **kwargs},
                                  "runs": goal_behind_cell(name, **kwargs)}), flush=True)
            else:
                print(json.dumps({"spec": {"variant": name, **kwargs}, **toy_run(name, **kwargs)}), flush=True)
    else:
        raise SystemExit("usage: python -B test_mppi_v3kb2.py --dump OUT.json | --toy-file SPEC.json ...")
