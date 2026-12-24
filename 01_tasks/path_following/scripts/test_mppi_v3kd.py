"""MPPI docking fix (owner approval 2026-11-27): variants v3kd (= v3k) and c3d (= c3) with the berth-leg speed weight
w_dock_speed = dt (w_goal (H - 1) / 2 + w_terminal) / v_tol (rule mppi_g39_fix.DOCK_SPEED_RULE_V2;
RESULT_wamv_mppi_docking_slow_20261127). CPU only, development inputs (synthetic berth, walls and field).

  * every OLDER variant is bit-identical to the tree before the fix (commit 3b5db70): journal parameter dicts and
    stamps (both vessels, both scalings) and 3-step dock / mission / goal rollouts (both vessels, frozen journal
    parameters, K reduced) against GOLDEN, computed on a git archive of 3b5db70 by running this file there
    (python -B test_mppi_v3kd.py --dump OUT);
  * v3kd / c3d differ from v3k / c3 ONLY in w_dock_speed, whose value is the formula (BlueBoat 2.75, WAM-V 12.43);
  * the harbour berth leg (mission mode) picks the fixed weight up, gate legs do not see it;
  * the certificate stamp records the rule version (dock_speed_rule), absent for every other variant.
The CUDA-graph capture rule for the new variants is covered by tests_g9/test_g9_heading_capture.py (it iterates
mppi_g39_fix.VARIANTS). Run: python -B -m pytest -p no:cacheprovider -q scripts/test_mppi_v3kd.py
"""
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

import mppi_controller as mc  # noqa: E402
import mppi_g39_fix as g39  # noqa: E402

VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
OLD_VARIANTS = ("base", "c1", "c2", "c3", "v3", "v3h", "v3c", "v3b", "v3k", "v3kn", "v3kr")   # VARIANTS at 3b5db70
MODES = ("dock", "mission", "goal")
K_TEST = 32
GOLDEN_SOURCE = "git archive 3b5db70 (scripts/mppi_controller.py, scripts/mppi_g39_fix.py before the docking fix)"
GOLDEN = {   # --dump of the pre-fix tree (see module docstring); sha256 of the JSON of each entry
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
    "params/v3kn/blueboat_v2/journal-scaling-v1": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3kn/blueboat_v2/journal-scaling-v2": "fb9d2ab77142f4995df60cc426f8a4ef84f5385b4d645ceb76252b58f5d990a5",
    "params/v3kn/wamv_vrx_v2_opt1/journal-scaling-v1": "79c32c4946b84e358ac0a651e902d4b5c2561c1f9432c30c6a967eeb8197f1e8",
    "params/v3kn/wamv_vrx_v2_opt1/journal-scaling-v2": "e804342153c4bd1b4876c103cbdb8966568f73064b99a74d2669fc79649031d0",
    "params/v3kr/blueboat_v2/journal-scaling-v1": "714ac033f1c299f7ef768731a2a093b8f8c127340b3bebd5bd35c9481a841b2d",
    "params/v3kr/blueboat_v2/journal-scaling-v2": "714ac033f1c299f7ef768731a2a093b8f8c127340b3bebd5bd35c9481a841b2d",
    "params/v3kr/wamv_vrx_v2_opt1/journal-scaling-v1": "f1bb7bc99e9ff1819425531d5ff2d98091c93376f5bbf7622af6bab7fb1262c6",
    "params/v3kr/wamv_vrx_v2_opt1/journal-scaling-v2": "a6d5c81ec4506f755009e978bd64638a768d74b874760be5aa08fee90d3ebdd9",
    "rollout/base/blueboat_v2/dock": "53f6291cc50aa689fbaeb76c5a5050b57ddf198fb0736de83295e2f9a1ae8f2f",
    "rollout/base/blueboat_v2/goal": "feb1816492e55d0f6f3a5374c30b5dfe408cc4af37efbe253059f4b82dbef036",
    "rollout/base/blueboat_v2/mission": "de176de891d8a6e35bd2ff31fde2edf24d412c9a8783e02b0873625a656a1923",
    "rollout/base/wamv_vrx_v2_opt1/dock": "1eef87813e96ce238f395be3fea59da6e966f9827ee8838259016fa69f37bc0f",
    "rollout/base/wamv_vrx_v2_opt1/goal": "20fa2c2dbfe303b935b6ea17f343813124051f543ba286f11011cf8d0c4d30cc",
    "rollout/base/wamv_vrx_v2_opt1/mission": "35b5680efea0cc1872895ca5a8568d7900b2c65ca08d8ae57071fbcfa8309ffa",
    "rollout/c1/blueboat_v2/dock": "8eb544bd225dda0ef59fa4833b81d60e6049739c89574536bf129dfe9b7f2ac5",
    "rollout/c1/blueboat_v2/goal": "feb1816492e55d0f6f3a5374c30b5dfe408cc4af37efbe253059f4b82dbef036",
    "rollout/c1/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c1/wamv_vrx_v2_opt1/dock": "99104f6d512dd21030d4d7d6a949d007d4019d58aa2dd2e839e49755223c6782",
    "rollout/c1/wamv_vrx_v2_opt1/goal": "20fa2c2dbfe303b935b6ea17f343813124051f543ba286f11011cf8d0c4d30cc",
    "rollout/c1/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/c2/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/c2/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/c2/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c2/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/c2/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/c2/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/c3/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/c3/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/c3/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/c3/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/c3/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/c3/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3b/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3b/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3b/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3b/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3b/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3b/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3c/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3c/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3c/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3c/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3c/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3c/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3h/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3h/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3h/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3h/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3h/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3h/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3k/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3k/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3k/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3k/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3k/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3k/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3kn/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3kn/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3kn/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3kn/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3kn/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
    "rollout/v3kn/wamv_vrx_v2_opt1/mission": "1ba3fe160e12752b65342acc21ecf5bf0892ee1deccdde35df67a1153398972f",
    "rollout/v3kr/blueboat_v2/dock": "bc46aa280684ee63f67bd0923ded8ae91abed8076b143147c819916fde2709ed",
    "rollout/v3kr/blueboat_v2/goal": "16d3f5d9ba93c391a5524bec583c9145ee87ebba6d64d8e48461f845b9e1fe63",
    "rollout/v3kr/blueboat_v2/mission": "d097b7f36aff587e37acce6e4bfd1676e2d5076ce3b4c26cc4866a6c4a7886ba",
    "rollout/v3kr/wamv_vrx_v2_opt1/dock": "b5d2439f9c232f09f6e0d5fdc19c9721f12804f73d9556bda581e93aabdc652a",
    "rollout/v3kr/wamv_vrx_v2_opt1/goal": "74bad17c2d58214400e880a8b35fca9ead574283e6fd7c1c4e17ae23bac74e20",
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
    """Two envs; row 0 far from its first gate (mission: gate leg for the whole horizon), row 1 next to the berth
    (inside the success radius, moving at 1 m/s); lengths x the vessel's length scale."""
    s = mc.vessel_length_scale(vessel)
    berth = [2.0 * s, 0.3 * s]
    gate0 = [-20.0 * s, 0.0]
    targets_dock = torch.tensor([[berth], [berth]])
    targets_mission = torch.tensor([[gate0, [-30.0 * s, 0.0], berth], [gate0, [-30.0 * s, 0.0], berth]])
    normals = torch.tensor([[[-1.0, 0.0], [-1.0, 0.0]], [[-1.0, 0.0], [-1.0, 0.0]]])
    state = torch.tensor([[0.0, 0.0, 0.1, 1.0, 0.05, 0.02], [0.4 * s, 0.1 * s, 0.05, 1.0, 0.0, 0.0]])
    ts = torch.arange(-3.0, 3.0, 0.25)
    wall = torch.stack((2.0 * s + 0.5 * s * ts / 3.0, torch.full_like(ts, 1.6 * s)), -1)       # one berth side wall
    centers = torch.stack((wall, wall), 0).float()
    radii = torch.full((2, len(ts)), 0.125 * s)
    active = torch.ones((2, len(ts)), dtype=torch.bool)
    n = g39.GRID_CELLS
    cell = 0.25 * s
    origin = torch.tensor([[-20.0 * s, -20.0 * s], [-20.0 * s, -20.0 * s]])
    gx = origin[0, 0] + cell * torch.arange(n, dtype=torch.float32)
    gy = origin[0, 1] + cell * torch.arange(n, dtype=torch.float32)
    Y, X = torch.meshgrid(gy, gx, indexing="ij")
    field = torch.sqrt((X - berth[0]) ** 2 + (Y - berth[1]) ** 2).reshape(1, -1).expand(2, -1).contiguous()
    dock_heading = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    return {"s": s, "targets_dock": targets_dock, "targets_mission": targets_mission, "normals": normals,
            "state": state, "centers": centers, "radii": radii, "active": active, "field": field, "origin": origin,
            "cell": torch.tensor([cell, cell]), "dock_heading": dock_heading}


def rollout_hex(params, vessel, mode):
    """3 control steps of ``mode`` from the same inputs: [action surge, action yaw, cost_min] per env and step."""
    x = _inputs(vessel)
    dyn = mc.VesselDynamicsV2(vessel)
    p = replace(params, K=K_TEST)
    ctrl = mc.MPPIController(2, "cpu", params=p, dynamics=dyn)
    if p.geodesic_potential:
        ctrl.set_potential(x["field"], x["origin"], x["cell"], torch.tensor([True, True]))
    if p.heading_reference:
        ctrl.set_heading_reference(torch.tensor([[0.6, 0.8], [1.0, 0.0]]), torch.tensor([True, False]))
    st = x["state"].clone()
    out = []
    for _ in range(3):
        kw = dict(goal_radius=2.5 * x["s"], mode=mode, obstacle_centers=x["centers"], obstacle_radii=x["radii"],
                  obstacle_active=x["active"])
        if mode == "dock":
            kw.update(targets=x["targets_dock"], dock_heading=x["dock_heading"])
        elif mode == "mission":
            kw.update(targets=x["targets_mission"], dock_heading=x["dock_heading"], gate_normals=x["normals"],
                      active_index=torch.tensor([0, 2]))
        else:
            kw.update(targets=x["targets_dock"])
        a, info = ctrl.rollout(st, **kw)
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


def _formula(p, v_tol):
    return (1.0 / 60.0) * (p.w_goal * (p.H - 1) / 2.0 + p.w_terminal) / v_tol


def test_older_variants_bit_identical_to_the_tree_before_the_fix():
    assert GOLDEN, "golden values not embedded"
    assert golden_table() == GOLDEN


def test_flags():
    assert g39.variant_flags("v3kd") == dict(g39.variant_flags("v3k"), dock_speed_terminal=True)
    assert g39.variant_flags("c3d") == dict(g39.variant_flags("c3"), dock_speed_terminal=True)
    for v in OLD_VARIANTS:
        assert "dock_speed_terminal" not in g39.variant_flags(v)
    assert g39.RELEASE_VARIANT == "c3"
    assert g39.VARIANTS[:len(OLD_VARIANTS)] == OLD_VARIANTS


def test_params_for_variant_needs_the_weight():
    import pytest
    with pytest.raises(ValueError):
        g39.params_for_variant(mc.MPPIParams(), "c3d")
    with pytest.raises(ValueError):
        g39.params_for_variant(mc.MPPIParams(), "c3d", dock_speed_terms={"rule": "other", "w_dock_speed": 1.0})


def test_fixed_variants_differ_only_in_w_dock_speed():
    want = {("blueboat_v2", mc.JOURNAL_SCALING_V2): 2.75, ("wamv_vrx_v2_opt1", mc.JOURNAL_SCALING_V2): 12.43}
    for fixed, base in g39.DOCK_SPEED_TERMINAL_OF.items():
        for vessel in VESSELS:
            for scaling in mc.JOURNAL_SCALINGS:
                with _variant(base):
                    pb, sb = mc.journal_mppi_params(vessel, mc.MPPIParams(), scaling=scaling)
                with _variant(fixed):
                    pf, sf = mc.journal_mppi_params(vessel, mc.MPPIParams(), scaling=scaling)
                db, df = pb.as_dict(), pf.as_dict()
                assert set(db) == set(df)
                assert {k for k in db if db[k] != df[k]} == {"w_dock_speed"}, (fixed, vessel, scaling)
                v_tol = 0.3 * (mc.vessel_scale_factors(vessel)["speed_ratio"] if scaling == mc.JOURNAL_SCALING_V2
                               else 1.0)
                assert df["w_dock_speed"] == _formula(pf, v_tol)
                assert df["w_dock_speed"] > db["w_dock_speed"]
                if (vessel, scaling) in want:
                    assert abs(df["w_dock_speed"] - want[(vessel, scaling)]) < 5e-3, (vessel, df["w_dock_speed"])
                # stamp: identical except the variant name and the new rule record
                assert {k: v for k, v in sf.items() if k not in ("g39_variant", "dock_speed_rule")} == \
                    {k: v for k, v in sb.items() if k != "g39_variant"}
                assert sf["g39_variant"] == fixed and "dock_speed_rule" not in sb
                rule = sf["dock_speed_rule"]
                assert rule["rule"] == g39.DOCK_SPEED_RULE_V2 == "usvbench-mppi-dock-speed-v2"
                assert rule["w_dock_speed"] == df["w_dock_speed"] and rule["replaced_w_dock_speed"] == db["w_dock_speed"]
                assert rule["H"] == pf.H and rule["w_terminal"] == pf.w_terminal and rule["v_tol"] == v_tol


def test_break_even_speed_is_v_tol():
    """The fixed weight makes v_tol the break-even closing speed with the terminal term counted (docstring of
    mppi_controller.dock_speed_terms); the old one put it at v_tol (1 + 2 w_terminal / (w_goal (H - 1)))."""
    for vessel in VESSELS:
        with _variant("v3k"):
            old, _ = mc.journal_mppi_params(vessel)
        with _variant("v3kd"):
            new, _ = mc.journal_mppi_params(vessel)
        dt = 1.0 / 60.0
        gain = dt * (new.w_goal * (new.H - 1) / 2.0 + new.w_terminal)
        assert abs(gain / new.w_dock_speed - 0.3) < 1e-12
        assert abs(gain / old.w_dock_speed - 0.3 * (1.0 + 2.0 * old.w_terminal / (old.w_goal * (old.H - 1)))) < 2e-3


def test_harbour_berth_leg_picks_up_the_fixed_weight():
    """mission mode (harbour): row 1 on the berth leg changes with v3kd, row 0 on a far gate leg does not; and
    v3kd == v3k with only w_dock_speed replaced, bit for bit (no other change reaches the rollout)."""
    for vessel in VESSELS:
        with _variant("v3k"):
            pk, _ = mc.journal_mppi_params(vessel)
        with _variant("v3kd"):
            pd, _ = mc.journal_mppi_params(vessel)
        hk = rollout_hex(pk, vessel, "mission")
        hd = rollout_hex(pd, vessel, "mission")
        assert rollout_hex(replace(pk, w_dock_speed=pd.w_dock_speed), vessel, "mission") == hd
        rows = lambda h, r: [h[i] for i in range(len(h)) if (i // 3) % 2 == r]      # noqa: E731
        assert rows(hk, 0) == rows(hd, 0), vessel
        assert rows(hk, 1) != rows(hd, 1), vessel
        assert rollout_hex(pk, vessel, "dock") != rollout_hex(pd, vessel, "dock")
        assert rollout_hex(pk, vessel, "goal") == rollout_hex(pd, vessel, "goal")     # no berth term outside


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--dump":
        table = golden_table()
        with open(sys.argv[2], "x", encoding="ascii") as fh:
            json.dump(table, fh, indent=1, sort_keys=True)
        print("DUMP %d entries -> %s" % (len(table), sys.argv[2]))
    else:
        raise SystemExit("usage: python -B test_mppi_v3kd.py --dump OUT.json (pytest runs the tests)")
