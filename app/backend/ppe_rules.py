"""Regole sui DPI applicate alle detection di ogni frame.

- filter_dpi_by_person_overlap: tiene una detection DPI (casco, gilet, guanti)
  solo se almeno PPE_PERSON_OVERLAP_THRESHOLD del suo bbox sta dentro una persona;
- evaluate_ppe_wearing: verifica il corretto indossamento di casco (sopra il
  volto e allineato) e gilet (zona centrale del corpo) e aggiunge a ogni
  detection "wearing_status" ("compliant" / "warning") ed eventuale "warning".

I bbox sono nel formato [x, y, larghezza, altezza] (vedi detection.detection_rows).
Le soglie sono in config.py.
"""
from __future__ import annotations

from typing import Any

from .config import (
    FACE_PERSON_OVERLAP_THRESHOLD,
    PPE_CLASSES,
    PPE_PERSON_OVERLAP_THRESHOLD,
    VEST_BODY_OVERLAP_THRESHOLD,
)


def bbox_area_coverage(inner_box: list[float], outer_box: list[float]) -> float:
    x, y, width, height = inner_box
    outer_x, outer_y, outer_width, outer_height = outer_box
    area = width * height
    if area <= 0:
        return 0.0
    intersection_width = max(0, min(x + width, outer_x + outer_width) - max(x, outer_x))
    intersection_height = max(0, min(y + height, outer_y + outer_height) - max(y, outer_y))
    return intersection_width * intersection_height / area


def filter_dpi_by_person_overlap(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    person_boxes = [row["bbox"] for row in rows if row["class_name"] == "persona"]
    filtered_rows = []
    for row in rows:
        if row["class_name"] not in PPE_CLASSES:
            filtered_rows.append(row)
            continue

        if any(
            bbox_area_coverage(row["bbox"], person_box) >= PPE_PERSON_OVERLAP_THRESHOLD
            for person_box in person_boxes
        ):
            filtered_rows.append(row)
    return filtered_rows


def evaluate_ppe_wearing(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    people = [row for row in rows if row["class_name"] == "persona"]
    faces = [row for row in rows if row["class_name"] == "volto"]
    evaluated_rows = []

    for row in rows:
        class_name = row["class_name"]
        if class_name not in {"casco", "gilet"}:
            evaluated_rows.append(row)
            continue

        person = max(
            people,
            key=lambda candidate: bbox_area_coverage(row["bbox"], candidate["bbox"]),
            default=None,
        )
        warning = None
        if person is None or bbox_area_coverage(row["bbox"], person["bbox"]) < PPE_PERSON_OVERLAP_THRESHOLD:
            warning = "Persona di riferimento non rilevata"
        elif class_name == "casco":
            face = max(
                (
                    candidate for candidate in faces
                    if bbox_area_coverage(candidate["bbox"], person["bbox"]) >= FACE_PERSON_OVERLAP_THRESHOLD
                ),
                key=lambda candidate: bbox_area_coverage(candidate["bbox"], person["bbox"]),
                default=None,
            )
            if face is None:
                warning = "Volto non rilevato: impossibile verificare il casco"
            else:
                helmet_x, helmet_y, helmet_width, helmet_height = row["bbox"]
                face_x, face_y, face_width, face_height = face["bbox"]
                horizontal_overlap = max(
                    0,
                    min(helmet_x + helmet_width, face_x + face_width) - max(helmet_x, face_x),
                )
                aligned_with_face = helmet_width > 0 and horizontal_overlap / helmet_width >= 0.5
                above_face = helmet_y + helmet_height / 2 < face_y + face_height / 2
                if not (aligned_with_face and above_face):
                    warning = "Casco non correttamente indossato"
        else:
            person_x, person_y, person_width, person_height = person["bbox"]
            central_body = [
                person_x + person_width * 0.15,
                person_y + person_height * 0.25,
                person_width * 0.7,
                person_height * 0.5,
            ]
            if bbox_area_coverage(row["bbox"], central_body) < VEST_BODY_OVERLAP_THRESHOLD:
                warning = "Gilet non correttamente indossato"

        evaluated_rows.append({
            **row,
            "wearing_status": "warning" if warning else "compliant",
            **({"warning": warning} if warning else {}),
        })

    return evaluated_rows
