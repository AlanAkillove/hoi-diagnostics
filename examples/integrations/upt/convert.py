"""Convert JSON-serialized UPT detections to hoi-diag triplets."""

import argparse
import json
from pathlib import Path


def convert(data):
    predictions = []
    for image in data["images"]:
        boxes = image["boxes"]
        subjects, objects = image["pairing"]
        sx = image["gt_size"][1] / image["size"][1]
        sy = image["gt_size"][0] / image["size"][0]

        def scale(index):
            if not 0 <= index < len(boxes):
                raise ValueError("invalid box index")
            x1, y1, x2, y2 = boxes[index]
            return [sx*x1, sy*y1, sx*x2, sy*y2]

        rows = zip(subjects, objects, image["objects"], image["labels"], image["scores"], strict=True)
        for rank, (h, o, category, verb, score) in enumerate(rows):
            predictions.append(dict(
                image_id=image["image_id"], prediction_id=f"{image['image_id']}:{rank}",
                human_bbox=scale(h), object_bbox=scale(o), score=score,
                object_category=data["object_map"][str(category)], action=data["verb_map"][str(verb)],
            ))
    return {"predictions": predictions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    converted = convert(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(converted, indent=2), encoding="utf-8")
