"""Typed data contracts and loaders for HOI diagnostics.

Coordinate convention
---------------------
All boxes are ``[x1, y1, x2, y2]`` in **image pixels**, **zero-based,
half-open** (pixel ``i`` covers the interval ``[i, i + 1)``), the same
convention used by PyTorch / torchvision detection boxes.  A box must satisfy
``x2 > x1`` and ``y2 > y1``.

Scores
------
``score`` is an arbitrary finite ordering key (usually a model confidence).
It does not have to be a calibrated probability.

Input forms
-----------
A ground-truth or prediction file can be

* a JSON object ``{"images": [...], "interactions": [...]}`` (``images`` is
  optional; the key may be ``"predictions"`` on the prediction side),
* a JSON list of interaction records, or
* JSON Lines (``.jsonl``; ``.gz`` suffixes are read transparently).

Prediction records come in two kinds:

1. **Triplet record** -- one predicted ``(human_box, object_box, object_category,
   action)`` with a single ``score``.
2. **Pair record** -- one box pair with ``action_scores`` (a mapping from legal
   actions to scores) and an optional ``raw_action_scores`` mapping over *all*
   actions (used only for "raw vs legal-masked" ranking diagnostics).

Pair records are expanded into triplet predictions for the legal actions they
list (see :func:`load_predictions`).
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

BBox = tuple[float, float, float, float]


class SchemaError(ValueError):
    """Raised when input data violates the hoi_diag schema."""


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise SchemaError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _require_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{where}: expected a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise SchemaError(f"{where}: expected a finite number, got {value!r}")
    return out


def parse_bbox(value: Any, where: str) -> BBox:
    """Validate and convert a box to a float tuple ``(x1, y1, x2, y2)``."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise SchemaError(f"{where}: bbox must be [x1, y1, x2, y2], got {value!r}")
    coords = tuple(_require_number(v, where) for v in value)
    x1, y1, x2, y2 = coords
    if not (x2 > x1 and y2 > y1):
        raise SchemaError(
            f"{where}: bbox must satisfy x2 > x1 and y2 > y1 (zero-based half-open xyxy), got {value!r}"
        )
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class ImageInfo:
    image_id: str
    width: float
    height: float

    def __post_init__(self) -> None:
        _require_str(self.image_id, "image_id")
        if not (math.isfinite(self.width) and math.isfinite(self.height) and self.width > 0 and self.height > 0):
            raise SchemaError(f"image {self.image_id!r}: width/height must be positive, got {self.width}x{self.height}")


@dataclass
class Taxonomy:
    """Object/action vocabulary, legal object->action map and special classes.

    Attributes
    ----------
    objects : tuple[str, ...]
        Object category names.  Should contain ``human_category`` when the
        dataset models human-human interactions (HICO-DET lists ``person``).
    actions : tuple[str, ...]
        Action names in canonical order.  This order defines the tie-break
        order for rank ties (lower index wins), matching vector-index
        semantics of multi-label classifiers.
    legal_actions : Mapping[str, tuple[str, ...]]
        Mapping from each object category to its legal actions (in canonical
        order).  Predictions with an action outside this list are rejected.
    human_category : str
        Object category used for the human role (``"person"``).  GT human
        boxes are box nodes tagged with this category; a prediction *object*
        box of this category may therefore match a GT human box node and
        vice versa (needed for human-human interactions, mirroring HICO-DET).
    null_action : str | None
        The "no interaction" action name (e.g. ``"no_interaction"``), or
        ``None`` when the taxonomy has no null class.  Null GT records and
        null predictions are kept in the data but excluded from the primary
        taxonomy by default.
    """

    objects: tuple[str, ...]
    actions: tuple[str, ...]
    legal_actions: Mapping[str, tuple[str, ...]]
    human_category: str = "person"
    null_action: str | None = None
    name: str = "taxonomy"

    def __post_init__(self) -> None:
        self.objects = tuple(self.objects)
        self.actions = tuple(self.actions)
        self.legal_actions = {k: tuple(v) for k, v in self.legal_actions.items()}
        if not self.objects:
            raise SchemaError(f"{self.name}: 'objects' must not be empty")
        if not self.actions:
            raise SchemaError(f"{self.name}: 'actions' must not be empty")
        if len(set(self.objects)) != len(self.objects):
            raise SchemaError(f"{self.name}: duplicate names in 'objects'")
        if len(set(self.actions)) != len(self.actions):
            raise SchemaError(f"{self.name}: duplicate names in 'actions'")
        if self.human_category not in self.objects:
            raise SchemaError(
                f"{self.name}: human_category {self.human_category!r} must be one of 'objects' "
                f"(add '{self.human_category}' to objects if the dataset uses human-human pairs)"
            )
        if self.null_action is not None and self.null_action not in self.actions:
            raise SchemaError(f"{self.name}: null_action {self.null_action!r} must be one of 'actions'")
        missing = set(self.objects) - set(self.legal_actions)
        extra = set(self.legal_actions) - set(self.objects)
        if missing or extra:
            raise SchemaError(
                f"{self.name}: 'legal_actions' keys must match 'objects' exactly "
                f"(missing={sorted(missing)}, extra={sorted(extra)})"
            )
        action_set = set(self.actions)
        for obj, acts in self.legal_actions.items():
            if len(set(acts)) != len(acts):
                raise SchemaError(f"{self.name}: duplicate actions in legal_actions[{obj!r}]")
            unknown = [a for a in acts if a not in action_set]
            if unknown:
                raise SchemaError(f"{self.name}: legal_actions[{obj!r}] contains unknown actions {unknown}")

    # -- lookups ---------------------------------------------------------
    def action_index(self, action: str) -> int:
        try:
            return self._action_index[action]
        except KeyError:
            raise SchemaError(f"unknown action {action!r} (not in taxonomy {self.name!r})") from None

    @property
    def _action_index(self) -> dict[str, int]:
        cache = getattr(self, "_action_index_cache", None)
        if cache is None:
            cache = {a: i for i, a in enumerate(self.actions)}
            self._action_index_cache = cache
        return cache

    def legal_for(self, object_category: str) -> tuple[str, ...]:
        try:
            return self.legal_actions[object_category]
        except KeyError:
            raise SchemaError(f"unknown object category {object_category!r} (not in taxonomy {self.name!r})") from None

    def is_legal(self, object_category: str, action: str) -> bool:
        return action in self.legal_for(object_category)

    def is_null(self, action: str) -> bool:
        return self.null_action is not None and action == self.null_action

    # -- (de)serialisation ----------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], name: str = "taxonomy") -> "Taxonomy":
        if not isinstance(data, Mapping):
            raise SchemaError(f"{name}: taxonomy must be a JSON object")
        for key in ("objects", "actions", "legal_actions"):
            if key not in data:
                raise SchemaError(f"{name}: missing required key {key!r}")
        objects = [_require_str(o, f"{name}.objects") for o in data["objects"]]
        actions = [_require_str(a, f"{name}.actions") for a in data["actions"]]
        raw_legal = data["legal_actions"]
        if not isinstance(raw_legal, Mapping):
            raise SchemaError(f"{name}: 'legal_actions' must be an object mapping object -> [actions]")
        legal: dict[str, tuple[str, ...]] = {}
        for obj, acts in raw_legal.items():
            if not isinstance(acts, (list, tuple)):
                raise SchemaError(f"{name}.legal_actions[{obj!r}]: expected a list of actions")
            legal[obj] = tuple(_require_str(a, f"{name}.legal_actions[{obj!r}]") for a in acts)
        human_category = data.get("human_category", "person")
        null_action = data.get("null_action", "no_interaction")
        if human_category is not None:
            human_category = _require_str(human_category, f"{name}.human_category")
        if null_action is not None:
            null_action = _require_str(null_action, f"{name}.null_action")
        return cls(
            objects=tuple(objects),
            actions=tuple(actions),
            legal_actions=legal,
            human_category=human_category if human_category is not None else "person",
            null_action=null_action,
            name=data.get("name", name) if isinstance(data.get("name"), str) else name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "objects": list(self.objects),
            "actions": list(self.actions),
            "legal_actions": {k: list(v) for k, v in self.legal_actions.items()},
            "human_category": self.human_category,
            "null_action": self.null_action,
        }


@dataclass(frozen=True)
class GTRecord:
    order: int
    image_id: str
    ground_truth_id: str
    human_bbox: BBox
    object_bbox: BBox
    object_category: str
    action: str


@dataclass(frozen=True)
class Prediction:
    order: int
    image_id: str
    prediction_id: str
    human_bbox: BBox
    object_bbox: BBox
    object_category: str
    action: str
    score: float
    pair_key: tuple[str, BBox, BBox, str]
    is_null: bool
    human_instance_id: str | None = None
    object_instance_id: str | None = None
    kind: str = "triplet"  # "triplet" | "pair" (expanded from a pair record)


@dataclass
class GroundTruth:
    records: list[GTRecord]
    images: dict[str, ImageInfo]
    name: str = "ground_truth"


@dataclass
class Predictions:
    rows: list[Prediction]
    pair_scores: dict[tuple, dict[str, float]]
    raw_pair_scores: dict[tuple, dict[str, float]]
    pair_order: list[tuple]
    images: dict[str, ImageInfo]
    n_records_read: int
    name: str = "predictions"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


def _iter_records(source: Any, list_key: str, where: str) -> Iterator[Mapping[str, Any]]:
    """Yield record dicts from a path, a list, or a mapping with a list key."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise SchemaError(f"{where}: file not found: {path}")
        text = _read_text(path)
        is_jsonl = path.name.lower().endswith((".jsonl", ".jsonl.gz"))
        if is_jsonl:
            for lineno, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SchemaError(f"{where}: line {lineno}: invalid JSON ({exc})") from None
                yield from _iter_records(rec, list_key, f"{where}: line {lineno}")
            return
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"{where}: invalid JSON ({exc})") from None
        yield from _iter_records(data, list_key, where)
        return
    if isinstance(source, Mapping):
        if list_key in source:
            items = source[list_key]
            if not isinstance(items, list):
                raise SchemaError(f"{where}: {list_key!r} must be a list")
            for i, item in enumerate(items):
                if not isinstance(item, Mapping):
                    raise SchemaError(f"{where}.{list_key}[{i}]: expected an object")
                yield item
            return
        # a single record object
        yield source
        return
    if isinstance(source, (list, tuple)):
        for i, item in enumerate(source):
            if not isinstance(item, Mapping):
                raise SchemaError(f"{where}[{i}]: expected an object, got {type(item).__name__}")
            yield item
        return
    raise SchemaError(f"{where}: unsupported input type {type(source).__name__}")


def _read_images(source: Any, where: str) -> dict[str, ImageInfo]:
    images: dict[str, ImageInfo] = {}
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.name.lower().endswith((".jsonl", ".jsonl.gz")):
            return images
        try:
            source = json.loads(_read_text(path))
        except (OSError, json.JSONDecodeError):
            return images
    if not (isinstance(source, Mapping) and "images" in source):
        return images
    items = source["images"]
    if not isinstance(items, list):
        raise SchemaError(f"{where}: 'images' must be a list")
    for i, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise SchemaError(f"{where}.images[{i}]: expected an object")
        image_id = _require_str(item.get("image_id"), f"{where}.images[{i}].image_id")
        width = _require_number(item.get("width"), f"{where}.images[{i}].width")
        height = _require_number(item.get("height"), f"{where}.images[{i}].height")
        if image_id in images:
            raise SchemaError(f"{where}: duplicate image entry {image_id!r}")
        images[image_id] = ImageInfo(image_id, width, height)
    return images


def load_taxonomy(source: Any, name: str = "taxonomy") -> Taxonomy:
    """Load a :class:`Taxonomy` from a JSON file path, dict, or :class:`Taxonomy`."""
    if isinstance(source, Taxonomy):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise SchemaError(f"taxonomy file not found: {path}")
        try:
            data = json.loads(_read_text(path))
        except json.JSONDecodeError as exc:
            raise SchemaError(f"{path}: invalid JSON ({exc})") from None
        return Taxonomy.from_dict(data, name=data.get("name", path.stem) if isinstance(data, Mapping) else name)
    if isinstance(source, Mapping):
        return Taxonomy.from_dict(source, name=name)
    raise SchemaError(f"unsupported taxonomy input type {type(source).__name__}")


def _make_images_from_record(images: dict[str, ImageInfo], rec: Mapping[str, Any], image_id: str, where: str) -> None:
    if "image_width" in rec or "image_height" in rec:
        if "image_width" not in rec or "image_height" not in rec:
            raise SchemaError(f"{where}: image_width and image_height must be given together")
        info = ImageInfo(
            image_id,
            _require_number(rec["image_width"], f"{where}.image_width"),
            _require_number(rec["image_height"], f"{where}.image_height"),
        )
        prev = images.get(image_id)
        if prev is not None and (prev.width != info.width or prev.height != info.height):
            raise SchemaError(f"{where}: conflicting image size for {image_id!r}")
        images[image_id] = info


def load_ground_truth(source: Any, taxonomy: Taxonomy | None = None, name: str | None = None) -> GroundTruth:
    """Load ground-truth interaction records.

    Raises :class:`SchemaError` on malformed records, duplicate explicit
    ``ground_truth_id`` values, non-finite/zero-area boxes, or (when a
    taxonomy is supplied) unknown categories/actions or illegal
    ``(object_category, action)`` combinations.
    """
    where = name or (str(source) if isinstance(source, (str, Path)) else "ground_truth")
    images = _read_images(source, where)
    records: list[GTRecord] = []
    seen_ids: set[str] = set()
    for i, rec in enumerate(_iter_records(source, "interactions", where)):
        rw = f"{where}[{i}]"
        image_id = _require_str(rec.get("image_id"), f"{rw}.image_id")
        human_bbox = parse_bbox(rec.get("human_bbox"), f"{rw}.human_bbox")
        object_bbox = parse_bbox(rec.get("object_bbox"), f"{rw}.object_bbox")
        obj = _require_str(rec.get("object_category"), f"{rw}.object_category")
        action = _require_str(rec.get("action"), f"{rw}.action")
        gt_id = rec.get("ground_truth_id")
        if gt_id is None:
            gt_id = f"gt:{image_id}:{sum(1 for r in records if r.image_id == image_id)}"
        gt_id = _require_str(gt_id, f"{rw}.ground_truth_id")
        if gt_id in seen_ids:
            raise SchemaError(f"{rw}: duplicate ground_truth_id {gt_id!r}")
        seen_ids.add(gt_id)
        if taxonomy is not None:
            taxonomy.legal_for(obj)  # raises on unknown object category
            if not taxonomy.is_legal(obj, action):
                raise SchemaError(
                    f"{rw}: illegal (object_category, action) = ({obj!r}, {action!r}) under taxonomy {taxonomy.name!r}"
                )
        _make_images_from_record(images, rec, image_id, rw)
        records.append(
            GTRecord(
                order=i,
                image_id=image_id,
                ground_truth_id=gt_id,
                human_bbox=human_bbox,
                object_bbox=object_bbox,
                object_category=obj,
                action=action,
            )
        )
    return GroundTruth(records=records, images=images, name=name or "ground_truth")


def load_predictions(source: Any, taxonomy: Taxonomy, name: str | None = None) -> Predictions:
    """Load predictions (triplet and/or pair records) and expand pair records.

    Pair records (those carrying ``action_scores``) are expanded into triplet
    predictions for every *legal* action listed in ``action_scores`` (in
    taxonomy order).  Scores for illegal actions are rejected in
    ``action_scores``; use ``raw_action_scores`` to supply scores over all
    actions for the raw-vs-legal ranking diagnostics.
    """
    where = name or (str(source) if isinstance(source, (str, Path)) else "predictions")
    records = list(_iter_records(source, "predictions", where))
    # allow the list key "interactions" as an alias for prediction files as well
    if not records and isinstance(source, Mapping) and "interactions" in source:
        records = list(_iter_records(source, "interactions", where))
    images = _read_images(source, where)

    rows: list[Prediction] = []
    pair_scores: dict[tuple, dict[str, float]] = {}
    raw_pair_scores: dict[tuple, dict[str, float]] = {}
    pair_order: list[tuple] = []
    pair_seen: set[tuple] = set()
    pair_record_keys: set[tuple] = set()
    seen_pred_ids: set[str] = set()
    explicit_ids: set[str] = set()
    action_set = set(taxonomy.actions)

    for i, rec in enumerate(records):
        rw = f"{where}[{i}]"
        image_id = _require_str(rec.get("image_id"), f"{rw}.image_id")
        human_bbox = parse_bbox(rec.get("human_bbox"), f"{rw}.human_bbox")
        object_bbox = parse_bbox(rec.get("object_bbox"), f"{rw}.object_bbox")
        obj = _require_str(rec.get("object_category"), f"{rw}.object_category")
        legal = taxonomy.legal_for(obj)  # raises on unknown category
        human_id = rec.get("human_instance_id")
        object_id = rec.get("object_instance_id")
        if human_id is not None:
            human_id = _require_str(human_id, f"{rw}.human_instance_id")
        if object_id is not None:
            object_id = _require_str(object_id, f"{rw}.object_instance_id")
        _make_images_from_record(images, rec, image_id, rw)
        pair_key = (image_id, human_bbox, object_bbox, obj)

        has_pair_scores = "action_scores" in rec
        has_triplet = "action" in rec or "score" in rec
        if has_pair_scores and has_triplet:
            raise SchemaError(f"{rw}: record mixes 'action'/'score' with 'action_scores'")
        if not has_pair_scores and not has_triplet:
            raise SchemaError(f"{rw}: record needs either ('action', 'score') or 'action_scores'")

        if has_pair_scores:
            raw_scores = rec["action_scores"]
            if not isinstance(raw_scores, Mapping) or not raw_scores:
                raise SchemaError(f"{rw}.action_scores: expected a non-empty object mapping action -> score")
            parsed: dict[str, float] = {}
            for a, s in raw_scores.items():
                if a not in action_set:
                    raise SchemaError(f"{rw}.action_scores: unknown action {a!r}")
                if not taxonomy.is_legal(obj, a):
                    raise SchemaError(
                        f"{rw}.action_scores: action {a!r} is not legal for object {obj!r} "
                        f"(illegal actions may only appear in 'raw_action_scores')"
                    )
                parsed[a] = _require_number(s, f"{rw}.action_scores[{a!r}]")
            raw_all = rec.get("raw_action_scores")
            raw_parsed: dict[str, float] = {}
            if raw_all is not None:
                if not isinstance(raw_all, Mapping) or not raw_all:
                    raise SchemaError(f"{rw}.raw_action_scores: expected a non-empty object")
                for a, s in raw_all.items():
                    if a not in action_set:
                        raise SchemaError(f"{rw}.raw_action_scores: unknown action {a!r}")
                    raw_parsed[a] = _require_number(s, f"{rw}.raw_action_scores[{a!r}]")
            if pair_key in pair_record_keys:
                raise SchemaError(
                    f"{rw}: duplicate pair record for the same (image, boxes, object_category); "
                    "at most one pair-level score record is allowed per pair"
                )
            pair_record_keys.add(pair_key)
            if pair_key not in pair_seen:
                pair_seen.add(pair_key)
                pair_order.append(pair_key)
            # triplet rows may already have supplied scores for this pair; keep
            # the first score seen per action for the pair-level lookup table
            merged = pair_scores.setdefault(pair_key, {})
            for a, s in parsed.items():
                merged.setdefault(a, s)
            if raw_parsed:
                raw_pair_scores[pair_key] = raw_parsed
            base_id = rec.get("pair_id")
            base_id = _require_str(base_id, f"{rw}.pair_id") if base_id is not None else f"pair:{image_id}:{len(pair_order) - 1}"
            for action in legal:  # taxonomy order keeps expansion deterministic
                if action not in parsed:
                    continue
                pid = f"{base_id}:{action}"
                if pid in explicit_ids:
                    raise SchemaError(f"{rw}: duplicate prediction id {pid!r}")
                explicit_ids.add(pid)
                rows.append(
                    Prediction(
                        order=len(rows),
                        image_id=image_id,
                        prediction_id=pid,
                        human_bbox=human_bbox,
                        object_bbox=object_bbox,
                        object_category=obj,
                        action=action,
                        score=parsed[action],
                        pair_key=pair_key,
                        is_null=taxonomy.is_null(action),
                        human_instance_id=human_id,
                        object_instance_id=object_id,
                        kind="pair",
                    )
                )
        else:
            action = _require_str(rec.get("action"), f"{rw}.action")
            if action not in action_set:
                raise SchemaError(f"{rw}.action: unknown action {action!r}")
            if not taxonomy.is_legal(obj, action):
                raise SchemaError(f"{rw}: illegal (object_category, action) = ({obj!r}, {action!r})")
            score = _require_number(rec.get("score"), f"{rw}.score")
            pid = rec.get("prediction_id")
            if pid is None:
                pid = f"pred:{image_id}:{len(rows)}"
            pid = _require_str(pid, f"{rw}.prediction_id")
            if pid in explicit_ids:
                raise SchemaError(f"{rw}: duplicate prediction_id {pid!r}")
            explicit_ids.add(pid)
            if pair_key not in pair_seen:
                pair_seen.add(pair_key)
                pair_order.append(pair_key)
            # first score wins for the pair-level lookup table (ranking only)
            pair_scores.setdefault(pair_key, {}).setdefault(action, score)
            rows.append(
                Prediction(
                    order=len(rows),
                    image_id=image_id,
                    prediction_id=pid,
                    human_bbox=human_bbox,
                    object_bbox=object_bbox,
                    object_category=obj,
                    action=action,
                    score=score,
                    pair_key=pair_key,
                    is_null=taxonomy.is_null(action),
                    human_instance_id=human_id,
                    object_instance_id=object_id,
                    kind="triplet",
                )
            )

    return Predictions(
        rows=rows,
        pair_scores=pair_scores,
        raw_pair_scores=raw_pair_scores,
        pair_order=pair_order,
        images=images,
        n_records_read=len(records),
        name=name or "predictions",
    )
