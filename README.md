# TRACER

This repository currently provides benchmark datasets, selected prompt templates for counterfactual generation, and pretrained weights for the main TRACER model. We will make the full source code publicly available once we finish organizing it.

## Datasets and checkpoints

| Dataset | Stage II weights |
|---|---|
| [ICEWS14](data/ICEWS14/) | [ICEWS14.pt](checkpoints/ICEWS14.pt) |
| [ICEWS05-15](data/ICEWS05-15/) | [ICEWS05-15.pt](checkpoints/ICEWS05-15.pt) |
| [ICEWS18](data/ICEWS18/) | [ICEWS18.pt](checkpoints/ICEWS18.pt) |
| [GDELT](data/GDELT/) | [GDELT.pt](checkpoints/GDELT.pt) |

Use Git LFS to download the checkpoint files. Each checkpoint contains model weights for the linked dataset and requires a compatible model implementation for inference.

## Prompt templates

[Pivot selection](prompts/pivot_selection.py) · [Intervention](prompts/intervention.py) · [Rollout](prompts/rollout.py) · [Validation](prompts/validation.py)

Preview the first request for ICEWS14 or run the [single-query example](prompts/run.py) with vLLM. The query arguments are subject ID, relation ID and timestamp.

~~~bash
python prompts/run.py --preview
CUDA_VISIBLE_DEVICES=1 python prompts/run.py --query 10 3 23 --output example.json
~~~

## Data attribution

The first four event fields are subject, relation, object and timestamp IDs. Each folder includes train, validation and test splits, ID mappings, dataset statistics and an entity–word graph.

The files are processed benchmark splits. Please cite the original providers and observe their terms.

- Boschee et al. (2015). [ICEWS Coded Event Data](https://doi.org/10.7910/DVN/28075). Harvard Dataverse.
- Leetaru and Schrodt (2013). [The GDELT Project](https://www.gdeltproject.org/). GDELT, Global Data on Events, Location, and Tone.
