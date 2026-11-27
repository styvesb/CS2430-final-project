# State of the project before the pivot to a comparison study (24 Nov 2026)

On 24 Nov 2026 the project changed direction: from "a new draft-guided residency method" to a comparison study of
existing approaches. Everything up to that point is frozen here and in the three artifacts below. Work after the pivot
goes into new reports; these three are not edited any more.

| Artifact | Link | State when frozen |
|---|---|---|
| Graphs page "Verify-Pass Residency Results" | https://claude.ai/artifact/DnTA3Gd1B1AsLmdm3DPTg2 | page `files/index.html` version 10, data `datasets/results` version 8 (`figures.json`, sha256 4e77fbc8006dc503...) |
| Report "Verify-Pass Residency: performance bottleneck report" | https://claude.ai/artifact/La9H75r5dnxdb6jezcbnKQ | revision 18 |
| Report "Verify-Pass Residency: project overview" | https://claude.ai/artifact/9VqpgpSR6bHDXG72iFfaqZ | revision 16 |

The two reports keep their history, so the frozen revision can be read back even if someone edits them later. A PDF or
Word copy can be saved from each report's Export menu.

In this folder:
* `graphs_page/`: the page source (`index.html`, `index.doc.json`), the data it draws (`figures.json`, `figures.csv`),
  the request table behind it (`all_requests.csv`) and the scripts that built them, as published.
* `README_results_root.md`: the results folder's README (index of steps 1 to 28) as it stood.

Not included in the graphs or reports: the runs `step28_headcost/mlpgpu_slots{768,1984,2976}` (MLP head scored on the
GPU) were still running at the pivot. Their results belong to the new reports.

The raw runs themselves (`step1_...` to `step28_...`) are unchanged and stay where they are.

Correction made after the freeze, at the user's request (24 Nov 2026): the graphs page and the bottleneck report said
the next-pass head was trained on "the train split of the 500-prompt workload". It was trained on the 1,463 training
requests of the merged 1,613-request dataset. Both texts now say so, and state that the ten benchmark prompts were
checked by text against all 1,613 prompts. This changed the graphs page to page version 12 and the bottleneck report
to revision 19. The copy of the page source in `graphs_page/` is the uncorrected version 10.

Later on 24 Nov 2026 the pivot was dropped after a talk with the professor, and the user lifted the freeze. The graphs
page then received the section on perfect knowledge and the MLP-head-on-GPU table (page version 13, data version 9).
The project's scope from then on: the tradeoff space of the original runtime with the MLP head, as in the midterm report.
