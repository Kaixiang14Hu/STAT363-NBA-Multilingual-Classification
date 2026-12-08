# Submission check

The proposed repository name is STAT363-NBA-Multilingual-Classification. Keep the first remote private and give the course staff access after confirming the sharing arrangement.

The dataset listing was reachable, but its license metadata and permission to redistribute underlying posts could not be established. The staged tree contains no raw posts, public handles, original Tweet IDs, local text reconstructions, evaluation predictions containing source text, credentials, notebook files, or encoder cache. The locally retained split manifests contain exact-text hashes, hashed source row keys, labels, source language, and split/relevance fields. Confirm sharing of those metadata with course staff before opening public access. These hashes remain linkable through a lawfully obtained source dataset.

The checkpoint files contain saved classification heads, normalization parameters and threshold metadata. They retain their original hashes. The XLM-R base weights are obtained from the pinned [upstream model](https://huggingface.co/FacebookAI/xlm-roberta-base). The largest committed file is the V3 head bundle at under 1 MiB. GitHub blocks files larger than [100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

On the existing Python 3.12/macOS environment, the root Python scripts compiled and loaded, all seven manifests restored from a local Kaggle export, label/range and exact split checks passed, and no score-eligible cross-partition character 3–5 gram cosine reached .85. This cannot rule out semantic or same-event overlap. The repo replayed 24 new AI-reference and 32 historical human-reference aggregate rows, plus 336 class confusion rows. Metrics matched within 1e-12. The V5 AI-reference probabilities and three-language smoke scores were identical. Historical maximum probability delta was 1.19e-6, with unchanged decisions. Single-text prediction from another working directory and a mixed CSV batch passed. No clean installation or full retraining was performed.

This repository is a local submission candidate. The original historical workspace remains separate.

The release commit excludes the seven split manifests and does not contain the original submission commit in its history. It includes five aggregate figures and their captions.
