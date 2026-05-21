# Decodability is Not Causal Alignment

This repository contains the data, scripts, outputs, and paper source for:

**Decodability is Not Causal Alignment: Intervention-Based Evaluation of Sequential Language Representations**

## Overview

This project evaluates whether sequential language representations behave locally under controlled interventions.

The central question is:

> If a language representation encodes a state variable, does it also change locally and at the correct timestep when that variable changes under intervention?

The paper studies synthetic hotel operational logs with known temporal state variables and controlled interventions. It compares:

1. Gold/oracle structured temporal states
2. Silver LLM-extracted structured states
3. Raw dense embeddings
4. Out-of-fold probe-decoded latent states

The main finding is that dense embeddings can contain recoverable state information, but raw embedding geometry does not always expose that information as clean intervention-local temporal behavior.

## Repository structure

```text
data/
  raw/                 Raw gold synthetic examples
  processed/           Gold/silver intervention and temporal prefix datasets

scripts/
  build/               Dataset, prefix, and embedding build scripts
  validation/          Dataset validation scripts
  evaluation/          Evaluation and report-building scripts
  evaluation/latent/   Raw embedding, onset, baseline, and probe analyses

outputs/
  evaluation/          Final evaluation reports used in the paper
  validation/          Validation reports

figures/               Paper figures
paper/                 LaTeX source and bibliography