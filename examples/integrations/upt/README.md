# UPT detections to HOI triplets

Run from the repository root after installing hoi-diag.

```bash
python examples/integrations/upt/convert.py examples/integrations/upt/example.json demo_output_upt.json
hoi-diag diagnose --gt examples/synthetic/ground_truth.json --pred demo_output_upt.json --taxonomy examples/synthetic/taxonomy.json --output demo_output/upt
```

The synthetic example swaps the two cups in img_05. Expect two association errors.
The command uses the entire demo GT, so all 12 GT interactions remain missed.

For [UPT postprocessing](https://github.com/fredzzhang/upt/blob/main/upt.py), serialize
boxes, pairing, objects, labels, scores and size via tensor.detach().cpu().tolist().
Add image_id and gt_size. Both sizes are [height, width]. Boxes are absolute xyxy
in the output frame. Only independent x/y resizing is supported. Undo padding or
cropping first. Pairing is 2 × N with person indices first. Provide object_map and
verb_map from your checkpoint vocabulary to the taxonomy strings. Example IDs are
invented. Use verb scores, not HOI class IDs. Each scored interaction becomes one
triplet in input order. Full raw action vectors cannot be recovered from these rows.
