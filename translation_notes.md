# Translation Notes

## Progress

| Source lines | Target file | Status |
| --- | --- | --- |
| 1-3927 | `translation/ultra_blog.zh.md` | Complete draft, merged, reviewed, and structurally checked |

## Style Decisions

- The main translated document contains only translated source content. Notes, status, and process information stay in this file.
- `The Ultra-Scale Playbook` is rendered as `超大规模训练实战手册` in the title to preserve both the "ultra-scale" and "playbook" senses.
- The source has several English typos. The Chinese translation follows the intended technical meaning without inserting translator comments into the main text.
- Source typo handling:
  - Source line 960 says `Fully Shared Data Parallelism`; the translation uses the technically correct `Fully Sharded Data Parallelism`, consistent with source line 3161.
  - Source line 2868 says `e5e2`; the translation uses `e5m2`, consistent with the float8 table and the later source mention.
- Review pass:
  - Four GPT-5.5 xhigh workers produced the chunk drafts.
  - Four GPT-5.5 xhigh reviewers checked omission/addition, technical wording, and global terminology.
  - Applied review fixes for ZeRO/FSDP naming, PyTorch casing, Transformer casing, TP/SP overlap wording, pipeline "bite-sized" wording, AllReduce cost wording, and ReduceScatter explanation.

## Verification

Latest structural check:

```bash
python3 tools/check_translation.py --source source/ultra_blog.md --translation translation/ultra_blog.zh.md --source-lines 1:3927
```

Result: PASS. The check verifies heading levels, link/image targets, template placeholders, and inline code spans. Protected-term count warnings are expected after normalizing source typos/casing and adding Chinese glossary clarifications.
