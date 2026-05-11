# Review Summary

Final reviewed translation:

- `translation/ultra_blog.zh.md`

Review inputs:

- `review/review_part1_0001_1031.md`
- `review/review_part2_1032_2121.md`
- `review/review_part3_2122_3927.md`
- `review/review_terms_global.md`

Applied fixes:

- Clarified ZeRO-1 gradient tensor wording so it does not imply identical gradient values across replicas.
- Clarified ZeRO-2 reduce-scatter memory behavior.
- Rephrased "8x memory savings" as reducing memory usage to `1/8`.
- Changed TP AllReduce wording from "hidden after computation" to "masked/overlapped by computation".
- Replaced literal `bit-sized` with small chunks.
- Clarified TP degree should stay within GPUs per node.
- Fixed DRAM "sensors" wording to sensing circuitry.
- Rephrased Flash Attention's `S^2` cost sentence.
- Corrected ReduceScatter explanation and AllReduce phase cost explanation.
- Normalized `PyTorch`, `Transformer`, `ZeRO`, `Llama`, and `Fully Sharded Data Parallelism` terminology.

Final check:

```bash
python3 tools/check_translation.py --source source/ultra_blog.md --translation translation/ultra_blog.zh.md --source-lines 1:3927
```

Status: PASS.
