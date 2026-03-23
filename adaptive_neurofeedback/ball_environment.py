"""
Ball environment: neurofeedback mode (ERD/classifier drives ball) and data collection mode
(MI/rest words, ball follows cue, markers every 1s).
"""
import random
import pygame
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pylsl import StreamInfo, StreamOutlet, resolve_byprop, StreamInlet

from .config import (
    SAMPLE_RATE,
    EPOCH_SAMPLES,
    EPOCH_WINDOW_SEC,
    SENSITIVITY_THRESHOLD,
    BASELINE_DURATION_SEC,
    MARKER_REST,
    MARKER_MI,
    MARKER_BASELINE,
    EEG_STREAM_NAME,
    MARKER_STREAM_NAME,
    MIN_EPOCHS_PER_CLASS,
    TRIAL_DURATION_MIN,
    TRIAL_DURATION_MAX,
    CUE_DELAY_SEC,
    INTER_TRIAL_INTERVAL,
    COLLECTION_MODE,
    GROUND_Y,
    AIR_Y,
    BALL_RADIUS,
    GRAVITY,
    LIFT_SPEED_MAX,
    RANDOM_SEED,
)

SCREEN_W, SCREEN_H = 800, 600
BAR_X, BAR_Y = 20, 20
BAR_W, BAR_H = 120, 12
# Sliders: tune detection mid-game
SLIDER_X, SLIDER_Y = SCREEN_W - 180, 50
SLIDER_W, SLIDER_H = 150, 14
SLIDER_MIN, SLIDER_MAX = 0.15, 0.85
# Baseline multiplier (alpha): 0.3–2.0. Reference floor: 0–0.9 (prob value we treat as 0)
BASELINE_MULT_MIN, BASELINE_MULT_MAX = 0.3, 2.0
REF_FLOOR_MIN, REF_FLOOR_MAX = 0.0, 0.95


def run_baseline(marker_outlet, duration_sec=BASELINE_DURATION_SEC):
    """Push baseline marker and wait. Press ESC to quit."""
    marker_outlet.push_sample([MARKER_BASELINE])
    pygame.init()
    screen = pygame.display.set_mode((400, 150))
    pygame.display.set_caption("Baseline")
    font = pygame.font.SysFont(None, 24)
    clock = pygame.time.Clock()
    start = time.time()
    while time.time() - start < duration_sec:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return "quit"
        screen.fill((20, 20, 30))
        txt = font.render(f"Baseline recording... {int(duration_sec - (time.time() - start))}s left. ESC to quit.", True, (200, 200, 200))
        screen.blit(txt, (20, 50))
        pygame.display.flip()
        clock.tick(20)
    pygame.quit()
    return "ok"


def run_neurofeedback_phase(
    predictor,
    marker_outlet,
    on_advance,
    alpha_processor=None,
):
    """
    Neurofeedback: ball moves up with ERD/classifier. Press key to advance.
    Sliders: Reference (floor = 0), Baseline (alpha), Threshold.
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.RESIZABLE)
    pygame.display.set_caption("Adaptive NF — Neurofeedback")
    clock = pygame.time.Clock()
    ball_y = float(GROUND_Y - BALL_RADIUS)
    ball_vy = 0.0
    font = pygame.font.SysFont(None, 24)
    threshold = SENSITIVITY_THRESHOLD
    ref_floor = 0.0
    baseline_mult = 1.0
    active_slider = None
    running = True

    def get_sx():
        return screen.get_width() - 180

    def val_to_x(val, vmin, vmax):
        return get_sx() + (val - vmin) / (vmax - vmin) * SLIDER_W

    def x_to_val(x, vmin, vmax):
        frac = (x - get_sx()) / SLIDER_W
        return vmin + max(0, min(1, frac)) * (vmax - vmin)

    def in_slider(mx, my, sy):
        return (get_sx() <= mx <= get_sx() + SLIDER_W and
                sy - 12 <= my <= sy + SLIDER_H + 12)

    def prob_adjusted(prob):
        denom = 1.0 - ref_floor
        if denom < 0.01:
            return max(0.0, min(1.0, prob))
        return max(0.0, min(1.0, (prob - ref_floor) / denom))

    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return "quit"
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return "quit"
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    on_advance()
                    pygame.quit()
                    return "advance"
                elif e.key == pygame.K_LEFT:
                    ref_floor = max(REF_FLOOR_MIN, ref_floor - 0.05)
                elif e.key == pygame.K_RIGHT:
                    ref_floor = min(REF_FLOOR_MAX, ref_floor + 0.05)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    if in_slider(*e.pos, SLIDER_Y):
                        active_slider = "threshold"
                        threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                    elif in_slider(*e.pos, SLIDER_Y + 36):
                        active_slider = "ref"
                        ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                    elif alpha_processor and in_slider(*e.pos, SLIDER_Y + 72):
                        active_slider = "baseline"
                        baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)
            elif e.type == pygame.MOUSEBUTTONUP:
                if e.button == 1:
                    active_slider = None
            elif e.type == pygame.MOUSEMOTION and active_slider:
                if active_slider == "threshold":
                    threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                elif active_slider == "ref":
                    ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                elif active_slider == "baseline":
                    baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)

        if alpha_processor:
            alpha_processor.set_baseline_multiplier(baseline_mult)
        prob_raw = predictor.get_mi_prob()
        prob = prob_adjusted(prob_raw)
        if prob > threshold:
            lift = (prob - threshold) / (1.0 - threshold) * LIFT_SPEED_MAX if threshold < 1 else 0
            ball_vy = -min(lift, LIFT_SPEED_MAX)
        else:
            ball_vy = GRAVITY
        ball_y += ball_vy
        ball_y = max(AIR_Y, min(GROUND_Y - BALL_RADIUS, ball_y))
        screen.fill((20, 20, 30))
        pygame.draw.line(screen, (100, 100, 100), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
        pygame.draw.line(screen, (100, 100, 100), (0, AIR_Y), (SCREEN_W, AIR_Y), 2)
        pygame.draw.circle(screen, (0, 200, 255), (SCREEN_W // 2, int(ball_y)), BALL_RADIUS)
        txt = font.render("Neurofeedback — MI to lift ball. ENTER/SPACE = next | ESC = quit | ←→ reference", True, (200, 200, 200))
        screen.blit(txt, (20, SCREEN_H - 40))
        pygame.draw.rect(screen, (40, 40, 50), (BAR_X, BAR_Y, BAR_W, BAR_H))
        fill = int(BAR_W * max(0, min(1, prob)))
        if fill > 0:
            pygame.draw.rect(screen, (50, 200, 80), (BAR_X, BAR_Y, fill, BAR_H))
        thresh_x = int(BAR_X + BAR_W * max(0, min(1, threshold)))
        pygame.draw.line(screen, (255, 200, 80), (thresh_x, BAR_Y - 2), (thresh_x, BAR_Y + BAR_H + 2), 2)
        raw_suffix = f" (raw {prob_raw*100:.0f}%)" if ref_floor > 0.05 else ""
        bar_txt = font.render(f"MI: {prob*100:.0f}%{raw_suffix}", True, (180, 180, 180))
        screen.blit(bar_txt, (BAR_X + BAR_W + 8, BAR_Y - 2))
        # Threshold slider
        sx = get_sx()
        pygame.draw.rect(screen, (50, 50, 60), (sx, SLIDER_Y, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (255, 200, 80), (int(val_to_x(threshold, SLIDER_MIN, SLIDER_MAX)) - 4, SLIDER_Y - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Threshold: {threshold:.2f}", True, (255, 220, 120)), (sx, SLIDER_Y - 22))
        # Reference floor slider (treat this prob as 0 — fixes saturation)
        sy_ref = SLIDER_Y + 36
        pygame.draw.rect(screen, (50, 50, 60), (sx, sy_ref, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (120, 180, 255), (int(val_to_x(ref_floor, REF_FLOOR_MIN, REF_FLOOR_MAX)) - 4, sy_ref - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Reference: {ref_floor:.2f} (click or drag)", True, (150, 200, 255)), (sx, sy_ref - 22))
        # Baseline multiplier (alpha only)
        if alpha_processor:
            sy_base = SLIDER_Y + 72
            pygame.draw.rect(screen, (50, 50, 60), (sx, sy_base, SLIDER_W, SLIDER_H))
            pygame.draw.rect(screen, (180, 255, 120), (int(val_to_x(baseline_mult, BASELINE_MULT_MIN, BASELINE_MULT_MAX)) - 4, sy_base - 2, 8, SLIDER_H + 4))
            screen.blit(font.render(f"Baseline: {baseline_mult:.2f}x", True, (180, 255, 150)), (sx, sy_base - 22))
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()
    return "quit"


def run_neurofeedback_phase_bci_game(
    predictor,
    marker_outlet,
    lift_speed=10,
    symmetric=True,
    use_keyboard=False,
):
    """
    NF for BCI game: ball responds to model (or SPACE when use_keyboard=True).
    Returns: ("play_game", threshold) | ("collect_more", threshold) | ("quit", threshold).
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.RESIZABLE)
    cap = "Neurofeedback — SPACE = up/down" if use_keyboard else "Neurofeedback — Adjust threshold, then ENTER to play or C to collect more"
    pygame.display.set_caption(cap)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    ball_y = float(GROUND_Y - BALL_RADIUS)
    ball_vy = 0.0
    threshold = SENSITIVITY_THRESHOLD
    ref_floor = 0.0  # Prob value we treat as 0 — fixes saturation at 98-100%
    active_slider = None
    result = None
    space_held = False

    def get_sx():
        return screen.get_width() - 180

    def val_to_x(val, vmin, vmax):
        return get_sx() + (val - vmin) / (vmax - vmin) * SLIDER_W

    def x_to_val(x, vmin, vmax):
        frac = (x - get_sx()) / SLIDER_W
        return vmin + max(0, min(1, frac)) * (vmax - vmin)

    def in_slider(mx, my, sy):
        return (get_sx() <= mx <= get_sx() + SLIDER_W and
                sy - 12 <= my <= sy + SLIDER_H + 12)

    def prob_adjusted(raw_prob):
        """Remap [ref_floor, 1] -> [0, 1] so high baseline doesn't saturate."""
        if ref_floor >= 0.99:
            return max(0.0, min(1.0, raw_prob))
        denom = 1.0 - ref_floor
        if denom < 0.01:
            return max(0.0, min(1.0, raw_prob))
        return max(0.0, min(1.0, (raw_prob - ref_floor) / denom))

    while result is None:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                result = "quit"
                break
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    result = "quit"
                    break
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_g):
                    result = "play_game"
                    break
                elif e.key == pygame.K_c:
                    result = "collect_more"
                    break
                elif e.key == pygame.K_SPACE:
                    space_held = True
            elif e.type == pygame.KEYUP:
                if e.key == pygame.K_SPACE:
                    space_held = False
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    if in_slider(*e.pos, SLIDER_Y):
                        active_slider = "threshold"
                        threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                    elif in_slider(*e.pos, SLIDER_Y + 36):
                        active_slider = "ref"
                        ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
            elif e.type == pygame.MOUSEBUTTONUP:
                if e.button == 1:
                    active_slider = None
            elif e.type == pygame.MOUSEMOTION and active_slider:
                if active_slider == "threshold":
                    threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                elif active_slider == "ref":
                    ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)

        if result is not None:
            break

        prob_raw = (1.0 if space_held else 0.0) if use_keyboard else predictor.get_mi_prob()
        prob = prob_raw if use_keyboard else prob_adjusted(prob_raw)
        if prob > threshold:
            lift = (prob - threshold) / (1.0 - threshold) * lift_speed if threshold < 1 else lift_speed
            ball_vy = -min(lift, lift_speed)
        elif symmetric and threshold > 0:
            push = (threshold - prob) / threshold * lift_speed
            ball_vy = min(push, lift_speed)
        else:
            ball_vy = GRAVITY
        ball_y += ball_vy
        ball_y = max(AIR_Y, min(GROUND_Y - BALL_RADIUS, ball_y))

        screen.fill((20, 20, 30))
        pygame.draw.line(screen, (100, 100, 100), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
        pygame.draw.line(screen, (100, 100, 100), (0, AIR_Y), (SCREEN_W, AIR_Y), 2)
        pygame.draw.circle(screen, (0, 200, 255), (SCREEN_W // 2, int(ball_y)), BALL_RADIUS)
        help_txt = "SPACE = up/down | " if use_keyboard else ""
        txt = font.render(f"{help_txt}ENTER/G = Play | C = Collect more | ESC = quit", True, (200, 200, 200))
        screen.blit(txt, (20, SCREEN_H - 40))
        pygame.draw.rect(screen, (40, 40, 50), (BAR_X, BAR_Y, BAR_W, BAR_H))
        fill = int(BAR_W * max(0, min(1, prob)))
        if fill > 0:
            pygame.draw.rect(screen, (50, 200, 80), (BAR_X, BAR_Y, fill, BAR_H))
        thresh_x = int(BAR_X + BAR_W * max(0, min(1, threshold)))
        pygame.draw.line(screen, (255, 200, 80), (thresh_x, BAR_Y - 2), (thresh_x, BAR_Y + BAR_H + 2), 2)
        raw_suffix = f" (raw {prob_raw*100:.0f}%)" if not use_keyboard and ref_floor > 0.05 else ""
        bar_txt = font.render(f"MI: {prob*100:.0f}%{raw_suffix}", True, (180, 180, 180))
        screen.blit(bar_txt, (BAR_X + BAR_W + 8, BAR_Y - 2))
        sx = get_sx()
        pygame.draw.rect(screen, (50, 50, 60), (sx, SLIDER_Y, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (255, 200, 80), (int(val_to_x(threshold, SLIDER_MIN, SLIDER_MAX)) - 4, SLIDER_Y - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Threshold: {threshold:.2f}", True, (255, 220, 120)), (sx, SLIDER_Y - 22))
        sy_ref = SLIDER_Y + 36
        pygame.draw.rect(screen, (50, 50, 60), (sx, sy_ref, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (120, 180, 255), (int(val_to_x(ref_floor, REF_FLOOR_MIN, REF_FLOOR_MAX)) - 4, sy_ref - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Reference: {ref_floor:.2f} (treat as 0)", True, (150, 200, 255)), (sx, sy_ref - 22))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    return (result if result else "quit", threshold, ref_floor)


def run_collection_spacebar_cue(
    marker_outlet,
    collector,
    on_complete,
    min_epochs_per_class=10,
    lift_speed: float | None = None,
):
    """
    Data collection: ball follows SPACEBAR (up when held, down when released).
    Symmetric: same speed up and down. Markers from spacebar state.
    lift_speed: pixels per frame for up/down (default LIFT_SPEED_MAX).
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.RESIZABLE)
    pygame.display.set_caption("Data Collection — Hold SPACE for MI, release for Rest")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    speed = lift_speed if lift_speed is not None else LIFT_SPEED_MAX
    ball_y = float(GROUND_Y - BALL_RADIUS)
    ball_vy = 0.0
    mi_key_held = False
    n_mi, n_rest = 0, 0
    elapsed = 0.0
    dt = 1 / 60.0
    next_marker_at = 0.0

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return "quit"
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return "quit"
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    running = False
                    break
                elif e.key == pygame.K_SPACE:
                    mi_key_held = True
            elif e.type == pygame.KEYUP:
                if e.key == pygame.K_SPACE:
                    mi_key_held = False

        # Symmetric: same speed up (space held) and down (released). Match NF phase feel.
        if mi_key_held:
            ball_vy = -speed
        else:
            ball_vy = speed
        ball_y += ball_vy
        ball_y = max(AIR_Y, min(GROUND_Y - BALL_RADIUS, ball_y))

        if elapsed >= next_marker_at:
            marker_code = MARKER_MI if mi_key_held else MARKER_REST
            marker_outlet.push_sample([marker_code])
            if mi_key_held:
                n_mi += 1
            else:
                n_rest += 1
            next_marker_at += EPOCH_WINDOW_SEC
            if n_mi >= min_epochs_per_class and n_rest >= min_epochs_per_class:
                running = False
                break

        screen.fill((20, 20, 30))
        pygame.draw.line(screen, (100, 100, 100), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
        pygame.draw.line(screen, (100, 100, 100), (0, AIR_Y), (SCREEN_W, AIR_Y), 2)
        pygame.draw.circle(screen, (0, 200, 255), (SCREEN_W // 2, int(ball_y)), BALL_RADIUS)
        status = "MI" if mi_key_held else "Rest"
        sec_mi = int(n_mi * EPOCH_WINDOW_SEC)
        sec_rest = int(n_rest * EPOCH_WINDOW_SEC)
        txt = font.render(f"Hold SPACE for MI, release for Rest. ENTER when done. | {status} | MI: {sec_mi}s Rest: {sec_rest}s", True, (200, 200, 200))
        screen.blit(txt, (20, SCREEN_H - 40))
        pygame.display.flip()
        clock.tick(60)
        elapsed += dt

    pygame.quit()
    on_complete(collector.output_csv)
    return "complete"


def _run_collection_continuous_nf(
    marker_outlet,
    collector,
    on_complete,
    predictor,
    alpha_processor=None,
):
    """
    NF-style collection: ball responsive to signal, data collected as it happens.
    Hold SPACE for MI, release for Rest. ENTER when done.
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.RESIZABLE)
    pygame.display.set_caption("Adaptive NF — Data Collection (NF-style)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    ball_y = float(GROUND_Y - BALL_RADIUS)
    ball_vy = 0.0
    threshold = SENSITIVITY_THRESHOLD
    ref_floor = 0.0
    baseline_mult = 1.0
    active_slider = None
    mi_key_held = False
    n_mi, n_rest = 0, 0
    elapsed = 0.0
    dt = 1 / 60.0
    next_marker_at = 0.0

    def get_sx():
        return screen.get_width() - 180

    def val_to_x(val, vmin, vmax):
        return get_sx() + (val - vmin) / (vmax - vmin) * SLIDER_W

    def x_to_val(x, vmin, vmax):
        frac = (x - get_sx()) / SLIDER_W
        return vmin + max(0, min(1, frac)) * (vmax - vmin)

    def in_slider(mx, my, sy):
        return (get_sx() <= mx <= get_sx() + SLIDER_W and
                sy - 12 <= my <= sy + SLIDER_H + 12)

    def prob_adjusted(prob):
        denom = 1.0 - ref_floor
        if denom < 0.01:
            return max(0.0, min(1.0, prob))
        return max(0.0, min(1.0, (prob - ref_floor) / denom))

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return "quit"
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return "quit"
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    running = False
                    break
                elif e.key == pygame.K_SPACE:
                    mi_key_held = True
                elif e.key == pygame.K_LEFT:
                    ref_floor = max(REF_FLOOR_MIN, ref_floor - 0.05)
                elif e.key == pygame.K_RIGHT:
                    ref_floor = min(REF_FLOOR_MAX, ref_floor + 0.05)
            elif e.type == pygame.KEYUP:
                if e.key == pygame.K_SPACE:
                    mi_key_held = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if in_slider(*e.pos, SLIDER_Y):
                    active_slider = "threshold"
                    threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                elif in_slider(*e.pos, SLIDER_Y + 36):
                    active_slider = "ref"
                    ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                elif alpha_processor and in_slider(*e.pos, SLIDER_Y + 72):
                    active_slider = "baseline"
                    baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                active_slider = None
            elif e.type == pygame.MOUSEMOTION and active_slider:
                if active_slider == "threshold":
                    threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                elif active_slider == "ref":
                    ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                elif active_slider == "baseline":
                    baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)

        if alpha_processor:
            alpha_processor.set_baseline_multiplier(baseline_mult)
        prob_raw = predictor.get_mi_prob()
        prob = prob_adjusted(prob_raw)
        if prob > threshold:
            lift = (prob - threshold) / (1.0 - threshold) * LIFT_SPEED_MAX if threshold < 1 else 0
            ball_vy = -min(lift, LIFT_SPEED_MAX)
        else:
            ball_vy = GRAVITY
        ball_y += ball_vy * dt
        ball_y = max(AIR_Y, min(GROUND_Y - BALL_RADIUS, ball_y))

        if elapsed >= next_marker_at:
            marker_code = MARKER_MI if mi_key_held else MARKER_REST
            marker_outlet.push_sample([marker_code])
            if mi_key_held:
                n_mi += 1
            else:
                n_rest += 1
            next_marker_at += EPOCH_WINDOW_SEC
            if n_mi >= MIN_EPOCHS_PER_CLASS and n_rest >= MIN_EPOCHS_PER_CLASS:
                running = False
                break

        screen.fill((20, 20, 30))
        pygame.draw.line(screen, (100, 100, 100), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
        pygame.draw.line(screen, (100, 100, 100), (0, AIR_Y), (SCREEN_W, AIR_Y), 2)
        pygame.draw.circle(screen, (0, 200, 255), (SCREEN_W // 2, int(ball_y)), BALL_RADIUS)
        pygame.draw.rect(screen, (40, 40, 50), (BAR_X, BAR_Y, BAR_W, BAR_H))
        fill = int(BAR_W * max(0, min(1, prob)))
        if fill > 0:
            pygame.draw.rect(screen, (50, 200, 80), (BAR_X, BAR_Y, fill, BAR_H))
        thresh_x = int(BAR_X + BAR_W * max(0, min(1, threshold)))
        pygame.draw.line(screen, (255, 200, 80), (thresh_x, BAR_Y - 2), (thresh_x, BAR_Y + BAR_H + 2), 2)
        raw_suffix = f" (raw {prob_raw*100:.0f}%)" if ref_floor > 0.05 else ""
        bar_txt = font.render(f"MI: {prob*100:.0f}%{raw_suffix}", True, (180, 180, 180))
        screen.blit(bar_txt, (BAR_X + BAR_W + 8, BAR_Y - 2))
        sx = get_sx()
        pygame.draw.rect(screen, (50, 50, 60), (sx, SLIDER_Y, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (255, 200, 80), (int(val_to_x(threshold, SLIDER_MIN, SLIDER_MAX)) - 4, SLIDER_Y - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Threshold: {threshold:.2f}", True, (255, 220, 120)), (sx, SLIDER_Y - 22))
        sy_ref = SLIDER_Y + 36
        pygame.draw.rect(screen, (50, 50, 60), (sx, sy_ref, SLIDER_W, SLIDER_H))
        pygame.draw.rect(screen, (120, 180, 255), (int(val_to_x(ref_floor, REF_FLOOR_MIN, REF_FLOOR_MAX)) - 4, sy_ref - 2, 8, SLIDER_H + 4))
        screen.blit(font.render(f"Reference: {ref_floor:.2f} (click or drag)", True, (150, 200, 255)), (sx, sy_ref - 22))
        if alpha_processor:
            sy_base = SLIDER_Y + 72
            pygame.draw.rect(screen, (50, 50, 60), (sx, sy_base, SLIDER_W, SLIDER_H))
            pygame.draw.rect(screen, (180, 255, 120), (int(val_to_x(baseline_mult, BASELINE_MULT_MIN, BASELINE_MULT_MAX)) - 4, sy_base - 2, 8, SLIDER_H + 4))
            screen.blit(font.render(f"Baseline: {baseline_mult:.2f}x", True, (180, 255, 150)), (sx, sy_base - 22))
        status = "MI" if mi_key_held else "Rest"
        sec_mi = int(n_mi * EPOCH_WINDOW_SEC)
        sec_rest = int(n_rest * EPOCH_WINDOW_SEC)
        txt = font.render(f"Hold SPACE for MI, release for Rest. ENTER when done. | {status} | MI: {sec_mi}s Rest: {sec_rest}s", True, (200, 200, 200))
        screen.blit(txt, (20, SCREEN_H - 40))
        pygame.display.flip()
        clock.tick(60)
        elapsed += dt

    pygame.quit()
    on_complete(collector.output_csv)
    return "complete"


def run_collection_phase(
    marker_outlet,
    collector,
    on_complete,
    predictor=None,
    alpha_processor=None,
):
    """
    Data collection: words MI/rest, ball driven by signal (like NF). Collector feeds predictor.
    When predictor is used, threshold slider is available for mid-game tuning.
    If COLLECTION_MODE == "continuous_nf", runs NF-style: ball responsive, hold SPACE for MI.
    """
    if COLLECTION_MODE == "continuous_nf" and predictor is not None:
        return _run_collection_continuous_nf(marker_outlet, collector, on_complete, predictor, alpha_processor)

    random.seed(RANDOM_SEED)
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.RESIZABLE)
    pygame.display.set_caption("Adaptive NF — Data Collection")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 36)
    font_small = pygame.font.SysFont(None, 24)
    ball_y = float(GROUND_Y - BALL_RADIUS)
    ball_vy = 0.0
    threshold = SENSITIVITY_THRESHOLD
    ref_floor = 0.0
    baseline_mult = 1.0
    active_slider = None
    n_mi, n_rest = 0, 0
    max_trials = 50

    def get_sx():
        return screen.get_width() - 180

    def val_to_x(val, vmin, vmax):
        return get_sx() + (val - vmin) / (vmax - vmin) * SLIDER_W

    def x_to_val(x, vmin, vmax):
        frac = (x - get_sx()) / SLIDER_W
        return vmin + max(0, min(1, frac)) * (vmax - vmin)

    def in_slider(mx, my, sy):
        return (get_sx() <= mx <= get_sx() + SLIDER_W and
                sy - 12 <= my <= sy + SLIDER_H + 12)

    def prob_adjusted(prob):
        denom = 1.0 - ref_floor
        if denom < 0.01:
            return max(0.0, min(1.0, prob))
        return max(0.0, min(1.0, (prob - ref_floor) / denom))

    for trial in range(max_trials):
        label = 1 if (n_mi < n_rest or (n_mi == n_rest and random.random() < 0.5)) else 0
        if label == 1:
            n_mi += 1
        else:
            n_rest += 1
        duration = random.uniform(TRIAL_DURATION_MIN, TRIAL_DURATION_MAX)
        word = "MI" if label == 1 else "Rest"
        marker_code = MARKER_MI if label == 1 else MARKER_REST
        elapsed = 0.0
        dt = 1 / 60.0
        next_marker_at = 0.0
        while elapsed < duration:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return "quit"
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return "quit"
                    elif predictor and e.key == pygame.K_LEFT:
                        ref_floor = max(REF_FLOOR_MIN, ref_floor - 0.05)
                    elif predictor and e.key == pygame.K_RIGHT:
                        ref_floor = min(REF_FLOOR_MAX, ref_floor + 0.05)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and predictor:
                    if in_slider(*e.pos, SLIDER_Y):
                        active_slider = "threshold"
                        threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                    elif in_slider(*e.pos, SLIDER_Y + 36):
                        active_slider = "ref"
                        ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                    elif alpha_processor and in_slider(*e.pos, SLIDER_Y + 72):
                        active_slider = "baseline"
                        baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)
                elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                    active_slider = None
                elif e.type == pygame.MOUSEMOTION and active_slider and predictor:
                    if active_slider == "threshold":
                        threshold = x_to_val(e.pos[0], SLIDER_MIN, SLIDER_MAX)
                    elif active_slider == "ref":
                        ref_floor = x_to_val(e.pos[0], REF_FLOOR_MIN, REF_FLOOR_MAX)
                    elif active_slider == "baseline":
                        baseline_mult = x_to_val(e.pos[0], BASELINE_MULT_MIN, BASELINE_MULT_MAX)
            if predictor:
                if alpha_processor:
                    alpha_processor.set_baseline_multiplier(baseline_mult)
                prob_raw = predictor.get_mi_prob()
                prob = prob_adjusted(prob_raw)
                if prob > threshold:
                    lift = (prob - threshold) / (1.0 - threshold) * LIFT_SPEED_MAX if threshold < 1 else 0
                    ball_vy = -min(lift, LIFT_SPEED_MAX)
                else:
                    ball_vy = GRAVITY
            else:
                if elapsed >= CUE_DELAY_SEC:
                    if label == 1:
                        ball_vy = -LIFT_SPEED_MAX
                    else:
                        ball_vy = GRAVITY
                prob = 0.0
            ball_y += ball_vy * dt
            ball_y = max(AIR_Y, min(GROUND_Y - BALL_RADIUS, ball_y))
            if elapsed >= next_marker_at:
                marker_outlet.push_sample([marker_code])
                next_marker_at += EPOCH_WINDOW_SEC
            screen.fill((20, 20, 30))
            pygame.draw.line(screen, (100, 100, 100), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
            pygame.draw.line(screen, (100, 100, 100), (0, AIR_Y), (SCREEN_W, AIR_Y), 2)
            txt = font.render(word, True, (255, 255, 255))
            screen.blit(txt, (SCREEN_W // 2 - txt.get_width() // 2, SCREEN_H // 2 - 50))
            pygame.draw.circle(screen, (0, 200, 255), (SCREEN_W // 2, int(ball_y)), BALL_RADIUS)
            if predictor:
                pygame.draw.rect(screen, (40, 40, 50), (BAR_X, BAR_Y, BAR_W, BAR_H))
                fill = int(BAR_W * max(0, min(1, prob)))
                if fill > 0:
                    pygame.draw.rect(screen, (50, 200, 80), (BAR_X, BAR_Y, fill, BAR_H))
                thresh_x = int(BAR_X + BAR_W * max(0, min(1, threshold)))
                pygame.draw.line(screen, (255, 200, 80), (thresh_x, BAR_Y - 2), (thresh_x, BAR_Y + BAR_H + 2), 2)
                raw_suffix = f" (raw {prob_raw*100:.0f}%)" if ref_floor > 0.05 else ""
                bar_txt = font_small.render(f"MI: {prob*100:.0f}%{raw_suffix}", True, (180, 180, 180))
                screen.blit(bar_txt, (BAR_X + BAR_W + 8, BAR_Y - 2))
                sx = get_sx()
                pygame.draw.rect(screen, (50, 50, 60), (sx, SLIDER_Y, SLIDER_W, SLIDER_H))
                pygame.draw.rect(screen, (255, 200, 80), (int(val_to_x(threshold, SLIDER_MIN, SLIDER_MAX)) - 4, SLIDER_Y - 2, 8, SLIDER_H + 4))
                screen.blit(font_small.render(f"Threshold: {threshold:.2f}", True, (255, 220, 120)), (sx, SLIDER_Y - 22))
                sy_ref = SLIDER_Y + 36
                pygame.draw.rect(screen, (50, 50, 60), (sx, sy_ref, SLIDER_W, SLIDER_H))
                pygame.draw.rect(screen, (120, 180, 255), (int(val_to_x(ref_floor, REF_FLOOR_MIN, REF_FLOOR_MAX)) - 4, sy_ref - 2, 8, SLIDER_H + 4))
                screen.blit(font_small.render(f"Reference: {ref_floor:.2f} (click or drag)", True, (150, 200, 255)), (sx, sy_ref - 22))
                if alpha_processor:
                    sy_base = SLIDER_Y + 72
                    pygame.draw.rect(screen, (50, 50, 60), (sx, sy_base, SLIDER_W, SLIDER_H))
                    pygame.draw.rect(screen, (180, 255, 120), (int(val_to_x(baseline_mult, BASELINE_MULT_MIN, BASELINE_MULT_MAX)) - 4, sy_base - 2, 8, SLIDER_H + 4))
                    screen.blit(font_small.render(f"Baseline: {baseline_mult:.2f}x", True, (180, 255, 150)), (sx, sy_base - 22))
            info = font_small.render(f"Trial {trial+1} | MI: {n_mi} Rest: {n_rest} | ESC to quit", True, (150, 150, 150))
            screen.blit(info, (20, SCREEN_H - 30))
            pygame.display.flip()
            clock.tick(60)
            elapsed += dt
        if INTER_TRIAL_INTERVAL > 0:
            screen.fill((0, 0, 0))
            pygame.display.flip()
            time.sleep(INTER_TRIAL_INTERVAL)
        if n_mi >= MIN_EPOCHS_PER_CLASS and n_rest >= MIN_EPOCHS_PER_CLASS:
            break
    pygame.quit()
    on_complete(collector.output_csv)
    return "complete"
