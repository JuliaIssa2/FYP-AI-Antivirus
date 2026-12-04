# Cohort B translation task: attribution and licence handling (4 Dec 2026)

Status: proposed to the custodian; local, uncommitted. No training or release authorized.

- Source: `ymoslem/Tatoeba-Translations` at `c313a0934b5e2f50f78230fdedfe63ea36e1a05f` (repackaged Tatoeba, December 2024).
- Authority for author and licence: Tatoeba exports `sentences_detailed.tar.bz2` and `sentences_CC0.tar.bz2`, dated
  28 Nov 2026, from https://downloads.tatoeba.org/exports/ (hashes in
  `evidence/v2_eval_translation_attribution_2026-12-04.json`).
- A row is eligible only if both sentence ids are in the export with the same language and text and a recorded username or a
  CC0 listing.
- `adapter_generation/configs/translation_attribution_eval_v2b.tsv` lists every sentence of the 20 shards (training and
  held-out rows) with id, language, username and licence.

## How credit accompanies a shared artifact

- The B notebook uploads the TSV to the private B repository as `ATTRIBUTION_tatoeba_eval_v2b.tsv` before training.
- Any copy of the translation adapters, their shard rows or a dataset derived from them must include that file and this
  statement: "Training sentences from Tatoeba (https://tatoeba.org), CC BY 2.0 FR
  (https://creativecommons.org/licenses/by/2.0/fr/); authors listed per sentence. Sentences were selected and placed in a
  prompt template; their text is unchanged."
- If the TSV or shard file is committed to the public repository, it carries the same header.

## Limits

- The export's username is the sentence's recorded owner, which may differ from its first author.
- The exports have no per-sentence licence column beyond the CC0 listing; CC BY 2.0 FR follows from the downloads page.
- Translation links between the two ids come from the repackaged files and were not re-verified.
- Whether model weights trained on the sentences count as a derivative needing credit is not settled by the pages read; the
  rule above attaches credit anyway.
