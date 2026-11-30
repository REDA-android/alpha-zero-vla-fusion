from PIL import Image, ImageDraw


class VisualGridOverlay:
    """Draws a lightweight Battleship-style 0-999 coordinate grid on a copy of the frame
    sent to the VLM Coach (Set-of-Mark spatial grounding) to improve mouse click accuracy.
    """

    def __init__(self, divisions: int = 4) -> None:
        self.divisions = max(2, divisions)

    def annotate(self, frame: Image.Image) -> Image.Image:
        img = frame.copy()
        w, h = img.size
        draw = ImageDraw.Draw(img, "RGBA")

        step_n = 1000 // self.divisions
        for i in range(1, self.divisions):
            coord = i * step_n
            px = coord * (w - 1) // 999
            py = coord * (h - 1) // 999
            draw.line([(px, 0), (px, h - 1)], fill=(0, 255, 255, 95), width=1)
            draw.line([(0, py), (w - 1, py)], fill=(0, 255, 255, 95), width=1)
            draw.text((px + 3, 4), f"x={coord}", fill=(255, 255, 0, 220))
            draw.text((4, py + 3), f"y={coord}", fill=(255, 255, 0, 220))

        # Mark center (500, 500) crosshair subtly
        cx, cy = w // 2, h // 2
        draw.ellipse([(cx - 4, cy - 4), (cx + 4, cy + 4)], outline=(255, 80, 80, 180), width=1)
        return img
