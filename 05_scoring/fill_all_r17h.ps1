param([Parameter(Mandatory)][string]$Draft,[Parameter(Mandatory)][string]$OutTag,[string]$Cells='E:\Storage\Projects\USVBench\paper_r9_drafts_20261222\r17k_cells_with_harbour42.csv',[string]$Gap='',[string]$Repair='')
# As fill_all.ps1, for drafts with the merged figures (r17h and later). Whatever is not complete stays orange.
# Example: .\fill_all_r17h.ps1 -Draft r17h_draft_20261224 -OutTag r17i_draft_20261225 [-Gap gap.csv] [-Repair repair.csv]
$P=Split-Path $PSScriptRoot; $U='E:\Storage\Projects\USVBench'; $src="$P\$Draft"; $dst=if([IO.Path]::IsPathRooted($OutTag)){$OutTag}else{"$P\$OutTag"}; $fig="$P\figs_r17e_20261224"; $new="$dst\fig_src"
if(Test-Path $dst){ throw "exists: $dst" }
New-Item -ItemType Directory $new | Out-Null; Copy-Item "$src\*" $dst -Recurse -Exclude fig_src,*.aux,*.log,main.pdf
python -X utf8 "$PSScriptRoot\fill_tables.py" "$src\body.tex" $Cells "$dst\body.tex"; if($LASTEXITCODE){ throw 'tables stopped' }
$j="$U\迁回_20261215\第二批_论文和重判\解开\rejudge_bing_20261215"; $pairs="$U\迁回_20261215\论文数_第1到5项\item1_pairs.csv"
foreach($v in 'bb','wamv'){ $env:WEAK=$v
  python -X utf8 "$fig\make_weak_r17h.py" "$j\pidmppi_d01\rejudge_cells_wavesd4_bing.csv" $pairs $new $j "$U\fc_exam_20261215\scores\judge_cells.csv" "$U\dock42_exam_20261216\scores" "$U\dock43_exam_20261215\scores" $Cells; if($LASTEXITCODE){ throw 'weak-spot figure stopped' } }
Copy-Item "$new\weak_*_r17h.pdf" "$dst\figures" -Force
if($Gap){ python -X utf8 "$fig\fig_q4_r17h.py" "$dst\body.tex" $Gap; if($LASTEXITCODE){ throw 'figure 6 stopped' }; Copy-Item "$fig\new\q4_merged_r17h.pdf" "$dst\figures" -Force }
if($Repair){ python -X utf8 "$fig\slot_figs.py" repair $Repair; if($LASTEXITCODE){ throw 'figure 9 stopped' }; Copy-Item "$fig\new\ex_q7.pdf" "$dst\figures\ex_q7_r17f.pdf" -Force }
& "$P\r17e_scripts\compile.ps1" $dst
