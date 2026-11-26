"""
Các hàm dựng kết quả nhận diện biển báo cho giao diện Streamlit.

Danh sách detection được tạo một lần, sau đó dùng lại cho cả việc vẽ số trên
ảnh và dựng card thông tin. Nhờ vậy số thứ tự trên ảnh luôn khớp với card.
"""
from __future__ import annotations

import html
import textwrap
from typing import Any

import cv2
import numpy as np


# Màu BGR: badge vàng cam, viền đen, chữ đen để nổi bật trên ảnh.
BADGE_BG = (0, 215, 255)
BADGE_BORDER = (0, 0, 0)
BADGE_TEXT = (0, 0, 0)


def collect_detections(
    model: Any,
    image: np.ndarray,
    conf_threshold: float,
    sign_names: dict[str, str],
) -> list[dict[str, Any]]:
    """
    Chuyển kết quả model.predict hiện có thành list detection.

    Thứ tự detection giữ nguyên theo output của model. Mỗi phần tử được gán
    ``number`` tăng dần từ 1; đây là nguồn duy nhất cho số trên ảnh và card.
    Không đổi class mapping, threshold hay thuật toán của model.
    """
    detections: list[dict[str, Any]] = []

    results = model.predict(source=image, conf=conf_threshold)

    for result in results:
        obb = getattr(result, "obb", None)
        if obb is None or len(obb) == 0:
            continue

        boxes = obb.xyxyxyxy.cpu().numpy()
        classes = obb.cls.cpu().numpy()
        confs = obb.conf.cpu().numpy()

        for points, cls_id, conf in zip(boxes, classes, confs):
            raw_name = str(model.names[int(cls_id)])
            detections.append(
                {
                    "number": len(detections) + 1,
                    "raw_name": raw_name,
                    "full_name": sign_names.get(raw_name, ""),
                    "confidence": float(conf),
                    "points": points.reshape(-1, 2).astype(np.int32),
                }
            )

    return detections


def _clamp(value: int, low: int, high: int) -> int:
    """Giữ tọa độ badge nằm trong biên ảnh."""
    return max(low, min(value, high))


def _draw_number_badge(
    image: np.ndarray,
    center: tuple[int, int],
    radius: int,
    number: int,
) -> None:
    """Vẽ badge số tại vị trí đã đặt, không tự tính lại vị trí."""
    text = str(number)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    cv2.circle(
        image, center, radius, BADGE_BG, -1, cv2.LINE_AA
    )
    cv2.circle(
        image, center, radius, BADGE_BORDER, 2, cv2.LINE_AA
    )

    text_x = center[0] - text_width // 2
    text_y = center[1] + (text_height - baseline) // 2
    cv2.putText(
        image,
        text,
        (text_x, text_y),
        font,
        font_scale,
        BADGE_TEXT,
        thickness,
        cv2.LINE_AA,
    )


def _badge_radius(number: int) -> int:
    """Bán kính badge đủ chứa số, kể cả số có 2-3 chữ số."""
    (text_width, text_height), _ = cv2.getTextSize(
        str(number), cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
    )
    return max(14, text_width // 2 + 7, text_height // 2 + 7)


def _place_badge(
    anchor: tuple[int, int],
    radius: int,
    width: int,
    height: int,
    placed: list[tuple[int, int, int]],
) -> tuple[int, int]:
    """
    Tìm vị trí badge gần box nhưng không chồng lên badge đã đặt.

    Ưu tiên phía trên, sau đó các hướng xung quanh và các vòng xa dần. Với
    detection trùng/box sát nhau, badge được đẩy ra xa và có đường nối về box.
    """
    anchor_x, anchor_y = int(anchor[0]), int(anchor[1])
    step = 2 * radius + 6
    min_x, max_x = radius + 2, max(radius + 2, width - radius - 2)
    min_y, max_y = radius + 2, max(radius + 2, height - radius - 2)

    for ring in range(0, 20):
        vertical = radius + 8 + ring * step
        horizontal = radius + 10 + ring * step
        candidates = (
            (anchor_x, anchor_y - vertical),
            (anchor_x + horizontal, anchor_y - vertical),
            (anchor_x - horizontal, anchor_y - vertical),
            (anchor_x + horizontal, anchor_y),
            (anchor_x - horizontal, anchor_y),
            (anchor_x, anchor_y + vertical),
            (anchor_x + horizontal, anchor_y + vertical),
            (anchor_x - horizontal, anchor_y + vertical),
        )

        for raw_x, raw_y in candidates:
            center_x = _clamp(raw_x, min_x, max_x)
            center_y = _clamp(raw_y, min_y, max_y)

            if all(
                (center_x - old_x) ** 2 + (center_y - old_y) ** 2
                >= (radius + old_radius + 4) ** 2
                for old_x, old_y, old_radius in placed
            ):
                return center_x, center_y

    # Fallback cho ảnh rất nhỏ hoặc quá nhiều box: quét lưới để tìm chỗ trống.
    for center_y in range(min_y, max_y + 1, step):
        for center_x in range(min_x, max_x + 1, step):
            if all(
                (center_x - old_x) ** 2 + (center_y - old_y) ** 2
                >= (radius + old_radius + 4) ** 2
                for old_x, old_y, old_radius in placed
            ):
                return center_x, center_y

    return _clamp(anchor_x, min_x, max_x), _clamp(
        anchor_y - radius - 8, min_y, max_y
    )


def annotate_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """
    Vẽ bounding box và số thứ tự lên bản copy của ảnh gốc.

    Chỉ dùng ``detections`` đã tạo bởi ``collect_detections``; không tự sắp xếp
    lại hoặc sinh thêm detection. Badge được đặt không chồng nhau; nếu badge
    phải đẩy ra xa box, một đường nối sẽ chỉ về đúng box.
    """
    annotated = image.copy()
    placements: list[
        tuple[dict[str, Any], np.ndarray, tuple[int, int], tuple[int, int], int]
    ] = []
    placed_badges: list[tuple[int, int, int]] = []

    for detection in detections:
        points = detection["points"].reshape(-1, 2)
        top_x, top_y = min(
            points, key=lambda point: (int(point[1]), int(point[0]))
        )
        anchor = (int(top_x), int(top_y))
        radius = _badge_radius(int(detection["number"]))
        center = _place_badge(
            anchor,
            radius,
            image.shape[1],
            image.shape[0],
            placed_badges,
        )
        placed_badges.append((center[0], center[1], radius))
        placements.append((detection, points, anchor, center, radius))

    # Vẽ box trước, rồi đường nối, cuối cùng là badge để badge luôn nổi bật.
    for detection, points, _, _, _ in placements:
        polygon = points.reshape((-1, 1, 2))
        cv2.polylines(
            annotated,
            [polygon],
            isClosed=True,
            color=(0, 255, 0),
            thickness=3,
        )

    for detection, _, anchor, center, radius in placements:
        natural_center = (anchor[0], anchor[1] - radius - 8)
        if (
            abs(center[0] - natural_center[0]) > 2
            or abs(center[1] - natural_center[1]) > 2
        ):
            cv2.line(
                annotated,
                anchor,
                center,
                BADGE_BORDER,
                1,
                cv2.LINE_AA,
            )

    for detection, _, _, center, radius in placements:
        _draw_number_badge(annotated, center, radius, detection["number"])

    return annotated


def build_cards_html(detections: list[dict[str, Any]]) -> str:
    """
    Dựng lưới card responsive từ đúng danh sách detection đã dùng để vẽ ảnh.

    Grid tự co giãn theo bề rộng màn hình nên không cần giới hạn cứng số lượng
    biển báo. Trả về chuỗi rỗng khi không có detection.
    """
    if not detections:
        return ""

    cards: list[str] = []

    for detection in detections:
        number = int(detection["number"])
        raw_name = html.escape(str(detection["raw_name"]))
        full_name = str(detection.get("full_name") or "").strip()
        display_name = html.escape(full_name or str(detection["raw_name"]))
        confidence = float(detection["confidence"]) * 100

        cards.append(
            f"""
            <div class="ll-sign-card">
              <div class="ll-sign-card__head">
                <span class="ll-sign-card__number">{number}</span>
                <div>
                  <div class="ll-sign-card__title">{number} – {display_name}</div>
                  <div class="ll-sign-card__code">
                    Mã biển báo: <strong>{raw_name}</strong>
                  </div>
                </div>
              </div>
              <div class="ll-sign-card__meta">
                <span>Độ tin cậy</span>
                <strong>{confidence:.1f}%</strong>
              </div>
            </div>
            """
        )

    # Bỏ indentation của từng card để Markdown không hiểu nhầm thành code block.
    cards = [textwrap.dedent(card).strip() for card in cards]

    template = f"""
    <style>
      .ll-sign-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(260px, 100%), 1fr));
        gap: 16px;
        margin-top: 10px;
      }}
      .ll-sign-card {{
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
      }}
      .ll-sign-card__head {{
        display: flex;
        gap: 12px;
        align-items: flex-start;
      }}
      .ll-sign-card__number {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 34px;
        height: 34px;
        padding: 0 6px;
        border-radius: 17px;
        background: #16a34a;
        color: #ffffff;
        font-weight: 700;
        font-size: 17px;
        flex: 0 0 auto;
      }}
      .ll-sign-card__title {{
        font-size: 16px;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.35;
      }}
      .ll-sign-card__code {{
        margin-top: 2px;
        font-size: 13px;
        color: #64748b;
      }}
      .ll-sign-card__meta {{
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid #eef2f7;
        font-size: 14px;
        color: #475569;
      }}
      .ll-sign-card__meta strong {{
        color: #0f172a;
      }}
    </style>
    <div class="ll-sign-grid">
      __CARDS__
    </div>
    """

    return textwrap.dedent(template).replace("__CARDS__", "".join(cards)).strip()
