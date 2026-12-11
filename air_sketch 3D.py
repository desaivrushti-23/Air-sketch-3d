import os
os.environ["GEMINI_API_KEY"] = "AQ.Ab8RN6Js6dBCOo8CLZtKYLBjh-0kAJofZXk4lANYETW81EBlXw"

"""
Air Sketch 3D
-------------
Index finger up -> Draw
Open palm       -> Pen up
Fist held 1s    -> Gemini recognises your sketch, designs a 3D model of it,
                   and the model spins on your hand and talks to you.

Keys: c = clear everything, u = undo last stroke, q = quit
"""

import json
import math
import time
import threading
import cv2
import numpy as np
import mediapipe as mp

# ---------------- Settings ----------------
BRUSH_COLOR = (255, 220, 0)      # BGR (cyan-ish, like the video)
BRUSH_SIZE = 5
FIST_HOLD_SECONDS = 1.0
GEMINI_MODEL = "gemini-3.5-flash-lite"   # use the model name that worked for you
SMOOTHING = 0.5

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

TIPS = [8, 12, 16, 20]
PIPS = [6, 10, 14, 18]


# ====================================================================
#  GESTURES
# ====================================================================
def fingers_up(lm):
    return [lm[t].y < lm[p].y for t, p in zip(TIPS, PIPS)]


def detect_gesture(lm):
    idx, mid, ring, pinky = fingers_up(lm)
    if idx and not mid and not ring and not pinky:
        return "DRAW"
    if idx and mid and ring and pinky:
        return "PEN_UP"
    if not idx and not mid and not ring and not pinky:
        return "FIST"
    return "NONE"


# ====================================================================
#  TINY 3D ENGINE  (shapes -> triangles -> shaded polygons)
# ====================================================================
def _orient_outward(verts, faces):
    """Make every triangle face outward (shapes are convex and centred)."""
    out = []
    for a, b, c in faces:
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        centre = (verts[a] + verts[b] + verts[c]) / 3
        out.append((a, b, c) if np.dot(n, centre) >= 0 else (a, c, b))
    return np.array(out)


def mesh_sphere(nu=14, nv=10):
    v = []
    for i in range(nv + 1):
        phi = math.pi * i / nv
        for j in range(nu):
            th = 2 * math.pi * j / nu
            v.append((math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th)))
    f = []
    for i in range(nv):
        for j in range(nu):
            a = i * nu + j
            b = i * nu + (j + 1) % nu
            c = (i + 1) * nu + j
            d = (i + 1) * nu + (j + 1) % nu
            f += [(a, b, c), (b, d, c)]
    v = np.array(v, float)
    return v, _orient_outward(v, f)


def mesh_box():
    v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for a, b, c, d in quads:
        f += [(a, b, c), (a, c, d)]
    return v, _orient_outward(v, f)


def mesh_cone(n=16):
    v = [(0, 1, 0), (0, -1, 0)]
    for j in range(n):
        th = 2 * math.pi * j / n
        v.append((math.cos(th), -1, math.sin(th)))
    f = []
    for j in range(n):
        a, b = 2 + j, 2 + (j + 1) % n
        f += [(a, b, 0), (a, b, 1)]
    v = np.array(v, float)
    return v, _orient_outward(v, f)


def mesh_cylinder(n=16):
    v = [(0, 1, 0), (0, -1, 0)]
    for j in range(n):
        th = 2 * math.pi * j / n
        v.append((math.cos(th), 1, math.sin(th)))
    for j in range(n):
        th = 2 * math.pi * j / n
        v.append((math.cos(th), -1, math.sin(th)))
    f = []
    for j in range(n):
        j2 = (j + 1) % n
        t1, t2 = 2 + j, 2 + j2
        b1, b2 = 2 + n + j, 2 + n + j2
        f += [(t1, t2, 0), (b1, b2, 1), (t1, t2, b1), (t2, b2, b1)]
    v = np.array(v, float)
    return v, _orient_outward(v, f)


MESHES = {
    "sphere": mesh_sphere(),
    "ellipsoid": mesh_sphere(),
    "box": mesh_box(),
    "cone": mesh_cone(),
    "cylinder": mesh_cylinder(),
}


def rot_matrix(rx, ry, rz):
    rx, ry, rz = map(math.radians, (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def num_list(x, n, default):
    try:
        vals = [float(i) for i in x][:n]
        return vals + [default] * (n - len(vals))
    except Exception:
        return [default] * n


def build_model(parts):
    """parts (from Gemini JSON) -> (triangles Mx3x3, colours Mx3 in BGR)."""
    tris, cols = [], []
    for p in parts[:20]:
        shape = str(p.get("shape", "sphere")).lower()
        if shape not in MESHES:
            shape = "sphere"
        v, f = MESHES[shape]
        size = np.clip(num_list(p.get("size", [0.3]), 3, 0.3), 0.02, 2.0)
        if len(p.get("size", [])) == 1:
            size = np.array([size[0]] * 3)
        pos = np.clip(num_list(p.get("pos", [0, 0, 0]), 3, 0.0), -1.5, 1.5)
        rot = num_list(p.get("rot", [0, 0, 0]), 3, 0.0)
        color = np.clip(num_list(p.get("color", [200, 200, 200]), 3, 200), 0, 255)
        R = rot_matrix(*rot)
        vv = (v * size) @ R.T + pos
        tris.append(vv[f])                       # (m,3,3)
        cols.append(np.tile(color[::-1], (len(f), 1)))   # RGB -> BGR
    if not tris:
        return None
    return np.concatenate(tris), np.concatenate(cols)


LIGHT = np.array([0.4, 0.7, 0.8])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def render_model(img, model, cx, cy, scale, angle):
    """Draw the spinning 3D model onto img, centred at (cx, cy)."""
    tris, cols = model
    R = rot_matrix(14, math.degrees(angle), 0)      # tilt + spin
    t = tris @ R.T
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-9)
    visible = n[:, 2] > 0                            # facing the camera
    shade = 0.35 + 0.65 * np.clip(n @ LIGHT, 0, 1)
    depth = t[:, :, 2].mean(axis=1)
    order = np.argsort(depth)                        # far -> near
    for i in order:
        if not visible[i]:
            continue
        pts = np.stack([cx + t[i, :, 0] * scale, cy - t[i, :, 1] * scale], axis=1)
        pts = pts.astype(np.int32)
        c = tuple(int(x) for x in np.clip(cols[i] * shade[i], 0, 255))
        cv2.fillConvexPoly(img, pts, c)
        cv2.polylines(img, [pts], True, c, 1)


# ====================================================================
#  GEMINI  (recognise sketch + design 3D model + speech)
# ====================================================================
ai_result = {"text": "", "busy": False, "new": False, "model": None, "speech": ""}

PROMPT = """You are looking at a quick hand-drawn sketch made in the air.
1. Decide what the sketch most likely is (one thing, e.g. fish, star, house, cat).
2. Design a cute low-poly 3D model of it made from simple shapes.

Return ONLY JSON (no markdown) in exactly this form:
{
 "name": "fish",
 "speech": "Blub blub! Thanks for drawing me!",
 "parts": [
  {"shape":"sphere","pos":[0,0,0],"size":[0.7,0.45,0.35],"rot":[0,0,0],"color":[230,90,40]},
  {"shape":"cone","pos":[-0.85,0,0],"size":[0.3,0.35,0.1],"rot":[0,0,90],"color":[240,160,40]},
  {"shape":"sphere","pos":[0.4,0.15,0.3],"size":[0.08,0.08,0.08],"rot":[0,0,0],"color":[10,10,10]}
 ]
}
Rules:
- Coordinates: x right, y up, z toward the viewer. The whole model must fit inside -1..1 on every axis.
- shape is one of: sphere, box, cone, cylinder. size = half-size along x, y, z.
  A cone points up (+y) by default and a cylinder's axis is y. Use rot [rx,ry,rz] in degrees to turn parts.
- color is [R,G,B] 0-255. Use bright, cheerful colours.
- Use 6 to 14 parts. Add eyes (small dark spheres) for animals/creatures.
- The model should face the viewer (front toward +z) and look good while spinning.
- speech is a short, cute first-person line (max 8 words) as if the object is talking.
"""


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def ask_gemini(canvas_img):
    ai_result["busy"] = True
    ai_result["text"] = "Thinking..."
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        ok, buf = cv2.imencode(".png", canvas_img)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=buf.tobytes(), mime_type="image/png"), PROMPT],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = parse_json(response.text)
        model = build_model(data.get("parts", []))
        if model is None:
            raise ValueError("Gemini returned no 3D parts")
        ai_result["model"] = model
        ai_result["speech"] = str(data.get("speech") or f"I am a {data.get('name', 'drawing')}!")
        ai_result["text"] = ""
        ai_result["new"] = True
    except KeyError:
        ai_result["text"] = "Set GEMINI_API_KEY first."
    except Exception as e:
        ai_result["text"] = f"Error: {e}"
    finally:
        ai_result["busy"] = False


# ====================================================================
#  UI HELPERS
# ====================================================================
def wrap_lines(text, max_chars):
    words, line, lines = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > max_chars:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    lines.append(line)
    return lines


def draw_wrapped_text(img, text, x, y, max_chars=55, line_h=24):
    lines = wrap_lines(text, max_chars)
    box_h = line_h * len(lines) + 16
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 8, y - 22), (x + 480, y - 22 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (x, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_speech_bubble(img, text, cx, bottom_y):
    """White rounded bubble with a little tail pointing down at (cx, bottom_y)."""
    h, w = img.shape[:2]
    lines = wrap_lines(text, 22)
    line_h = 22
    tw = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for l in lines)
    bw, bh = tw + 24, line_h * len(lines) + 16
    x0 = int(np.clip(cx - bw / 2, 5, w - bw - 5))
    y0 = int(np.clip(bottom_y - bh - 12, 5, h - bh - 20))
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (40, 40, 40), 1)
    tail = np.array([[cx - 8, y0 + bh], [cx + 8, y0 + bh], [cx, y0 + bh + 12]], np.int32)
    cv2.fillConvexPoly(img, tail, (255, 255, 255))
    for i, l in enumerate(lines):
        cv2.putText(img, l, (x0 + 12, y0 + 12 + line_h * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)


# ====================================================================
#  MAIN
# ====================================================================
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        print("Cannot open webcam")
        return
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    strokes, current = [], None
    prev_pt, smooth_pt = None, None
    fist_start, submitted_this_fist = None, False

    model, speech = None, ""
    hand_cx, hand_cy, hand_scale = w // 2, h // 2, 90.0
    t0 = time.time()

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                        min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # a new 3D model arrived from Gemini
            if ai_result["new"]:
                model, speech = ai_result["model"], ai_result["speech"]
                ai_result["new"] = False
                canvas[:] = 0
                strokes.clear()
                prev_pt, current = None, None

            gesture = "NONE"
            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                lm = hand.landmark
                gesture = detect_gesture(lm)
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                # palm position + size (for placing the 3D model)
                px = np.mean([lm[i].x for i in (0, 5, 9, 13, 17)]) * w
                py = np.mean([lm[i].y for i in (0, 5, 9, 13, 17)]) * h
                palm = math.hypot((lm[0].x - lm[9].x) * w, (lm[0].y - lm[9].y) * h)
                hand_cx = 0.7 * hand_cx + 0.3 * px
                hand_cy = 0.7 * hand_cy + 0.3 * py
                hand_scale = 0.8 * hand_scale + 0.2 * max(50.0, palm * 1.1)

                tip = np.array([lm[8].x * w, lm[8].y * h])
                smooth_pt = tip if smooth_pt is None else (SMOOTHING * smooth_pt + (1 - SMOOTHING) * tip)
                pt = (int(smooth_pt[0]), int(smooth_pt[1]))

                if gesture == "DRAW":
                    if current is None:
                        current = []
                        strokes.append(current)
                    current.append(pt)
                    if prev_pt is not None:
                        cv2.line(canvas, prev_pt, pt, BRUSH_COLOR, BRUSH_SIZE)
                    prev_pt = pt
                    cv2.circle(frame, pt, 8, BRUSH_COLOR, -1)
                else:
                    prev_pt, current = None, None
                    if gesture == "PEN_UP":
                        cv2.circle(frame, pt, 10, (0, 255, 0), 2)

                if gesture == "FIST":
                    if fist_start is None:
                        fist_start = time.time()
                    held = time.time() - fist_start
                    cv2.rectangle(frame, (20, h - 40), (220, h - 20), (80, 80, 80), 2)
                    cv2.rectangle(frame, (20, h - 40),
                                  (20 + int(200 * min(held / FIST_HOLD_SECONDS, 1)), h - 20),
                                  (0, 200, 255), -1)
                    if (held >= FIST_HOLD_SECONDS and not submitted_this_fist
                            and not ai_result["busy"] and strokes):
                        submitted_this_fist = True
                        send = np.full_like(canvas, 255)
                        mask = canvas.any(axis=2)
                        send[mask] = (255 - canvas[mask]) // 2   # darker lines on white
                        threading.Thread(target=ask_gemini, args=(send,), daemon=True).start()
                else:
                    fist_start, submitted_this_fist = None, False
            else:
                prev_pt, current, smooth_pt = None, None, None
                fist_start, submitted_this_fist = None, False

            # merge drawing layer onto camera frame
            gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            _, inv = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY_INV)
            output = cv2.bitwise_and(frame, cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR))
            output = cv2.bitwise_or(output, canvas)

            # 3D model on the hand (hidden while you are drawing)
            if model is not None and gesture != "DRAW":
                angle = (time.time() - t0) * 1.4
                bob = math.sin((time.time() - t0) * 3) * 0.08 * hand_scale
                mcx, mcy = hand_cx, hand_cy - 0.9 * hand_scale + bob
                render_model(output, model, mcx, mcy, hand_scale, angle)
                if speech:
                    draw_speech_bubble(output, speech, mcx, mcy - 1.1 * hand_scale)

            cv2.putText(output, f"Gesture: {gesture}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(output, "Index: draw | Palm: pen up | Fist 1s: submit | c clear | u undo | q quit",
                        (20, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if ai_result["text"]:
                draw_wrapped_text(output, ai_result["text"], 20, 75)

            cv2.imshow("Air Sketch 3D", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                canvas[:] = 0
                strokes.clear()
                prev_pt, current = None, None
                model, speech = None, ""
                ai_result["text"] = ""
            elif key == ord("u") and strokes:
                strokes.pop()
                canvas[:] = 0
                for s in strokes:
                    for a, b in zip(s, s[1:]):
                        cv2.line(canvas, a, b, BRUSH_COLOR, BRUSH_SIZE)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
