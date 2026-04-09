import random
import sys

import pygame

"""
Neuro Pong

Classic pong with one twist:
- Player paddle is always pulled downward by constant "gravity"
- Neurofeedback (or SPACEBAR) raises the paddle
- Right paddle is controlled by a computer opponent

Controls:
- Hold SPACEBAR: raise your paddle (keyboard fallback / demo mode)
- ESC: quit
- SPACEBAR: start or restart after game over
"""

# Display
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
FPS = 60

# Gameplay tuning
WINNING_SCORE = 7
PADDLE_WIDTH = 22
PADDLE_HEIGHT = 140
BALL_SIZE = 18
PADDLE_MARGIN = 70
PLAYER_FALL_SPEED = 4.0
PLAYER_LIFT_SPEED = 8.0
AI_SPEED = 5.5
BALL_SPEED_X = 7.0
BALL_SPEED_Y = 4.5

# Colors
BG = (16, 18, 28)
MIDLINE = (58, 61, 86)
WHITE = (245, 245, 245)
PLAYER_COLOR = (80, 212, 166)
AI_COLOR = (236, 100, 74)


class GameState:
    """Holds score and phase state."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.has_started = False
        self.game_over = False
        self.player_score = 0
        self.ai_score = 0
        self.winner = ""


class Paddle:
    def __init__(self, x, y, width, height, color):
        self.x = float(x)
        self.y = float(y)
        self.width = width
        self.height = height
        self.color = color

    def draw(self, screen):
        pygame.draw.rect(
            screen,
            self.color,
            (int(self.x), int(self.y), self.width, self.height),
            border_radius=7,
        )

    def clamp(self, screen_height):
        self.y = max(0, min(screen_height - self.height, self.y))

    def get_rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.width, self.height)


class Ball:
    def __init__(self, size, speed_x, speed_y):
        self.width = size
        self.height = size
        self._base_speed_x = float(speed_x)
        self._base_speed_y = float(speed_y)
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.reset()

    def reset(self, serve_to_left=None):
        self.x = (SCREEN_WIDTH - self.width) / 2
        self.y = (SCREEN_HEIGHT - self.height) / 2

        if serve_to_left is None:
            serve_to_left = random.choice([True, False])
        self.vx = -self._base_speed_x if serve_to_left else self._base_speed_x

        self.vy = random.uniform(-self._base_speed_y, self._base_speed_y)
        if abs(self.vy) < 1.0:
            self.vy = 1.0 if self.vy >= 0 else -1.0

    def update(self):
        self.x += self.vx
        self.y += self.vy

    def draw(self, screen):
        pygame.draw.rect(
            screen,
            WHITE,
            (int(self.x), int(self.y), self.width, self.height),
            border_radius=4,
        )

    def get_rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.width, self.height)


class GameManager:
    """Main Neuro Pong manager."""

    def __init__(self, game_params=None):
        self._game_params = game_params or {}
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Neuro Pong")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 50)
        self.font_small = pygame.font.SysFont(None, 34)

        self.winning_score = int(self._game_params.get("winning_score", WINNING_SCORE))
        self.player_fall_speed = float(self._game_params.get("player_fall_speed", PLAYER_FALL_SPEED))
        self.player_lift_speed = float(self._game_params.get("player_lift_speed", PLAYER_LIFT_SPEED))
        self.ai_speed = float(self._game_params.get("ai_speed", AI_SPEED))
        self.ball_speed_x = float(self._game_params.get("ball_speed_x", BALL_SPEED_X))
        self.ball_speed_y = float(self._game_params.get("ball_speed_y", BALL_SPEED_Y))

        self.state = GameState()
        self.eeg_interface = None
        self._player_lift_strength = 0.0
        self._spawn_objects()

    def _spawn_objects(self):
        center_y = (SCREEN_HEIGHT - PADDLE_HEIGHT) / 2
        self.player = Paddle(
            x=PADDLE_MARGIN,
            y=center_y,
            width=PADDLE_WIDTH,
            height=PADDLE_HEIGHT,
            color=PLAYER_COLOR,
        )
        self.ai = Paddle(
            x=SCREEN_WIDTH - PADDLE_MARGIN - PADDLE_WIDTH,
            y=center_y,
            width=PADDLE_WIDTH,
            height=PADDLE_HEIGHT,
            color=AI_COLOR,
        )
        self.ball = Ball(BALL_SIZE, self.ball_speed_x, self.ball_speed_y)

    def _read_player_lift(self):
        if self.eeg_interface is not None:
            if hasattr(self.eeg_interface, "get_proportional_lift"):
                lift = self.eeg_interface.get_proportional_lift()
                if lift is not None:
                    return max(0.0, min(1.0, float(lift)))
            if hasattr(self.eeg_interface, "get_gravity_state"):
                in_air = self.eeg_interface.get_gravity_state()
                if in_air is not None:
                    return 1.0 if in_air else 0.0
        keys = pygame.key.get_pressed()
        return 1.0 if keys[pygame.K_SPACE] else 0.0

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_SPACE and (not self.state.has_started or self.state.game_over):
                    self.reset_game()
                    self.state.has_started = True

        self._player_lift_strength = self._read_player_lift()

    def _update_player(self):
        self.player.y += self.player_fall_speed
        self.player.y -= self._player_lift_strength * self.player_lift_speed
        self.player.clamp(SCREEN_HEIGHT)

    def _update_ai(self):
        target_y = self.ball.y + (self.ball.height / 2) - (self.ai.height / 2)
        if self.ai.y < target_y:
            self.ai.y += min(self.ai_speed, target_y - self.ai.y)
        elif self.ai.y > target_y:
            self.ai.y -= min(self.ai_speed, self.ai.y - target_y)
        self.ai.clamp(SCREEN_HEIGHT)

    def _handle_wall_bounce(self):
        if self.ball.y <= 0:
            self.ball.y = 0
            self.ball.vy = abs(self.ball.vy)
        elif self.ball.y + self.ball.height >= SCREEN_HEIGHT:
            self.ball.y = SCREEN_HEIGHT - self.ball.height
            self.ball.vy = -abs(self.ball.vy)

    def _handle_paddle_bounce(self, paddle, is_player):
        moving_toward_paddle = self.ball.vx < 0 if is_player else self.ball.vx > 0
        if not moving_toward_paddle:
            return

        if not self.ball.get_rect().colliderect(paddle.get_rect()):
            return

        if is_player:
            self.ball.x = paddle.x + paddle.width
        else:
            self.ball.x = paddle.x - self.ball.width

        self.ball.vx *= -1

        # Higher/lower hits add vertical angle.
        ball_center = self.ball.y + self.ball.height / 2
        paddle_center = paddle.y + paddle.height / 2
        relative = (ball_center - paddle_center) / (paddle.height / 2)
        relative = max(-1.0, min(1.0, relative))
        self.ball.vy = relative * self.ball_speed_y * 1.5

        # Slight acceleration after each paddle hit.
        speed_cap = self.ball_speed_x * 1.8
        if self.ball.vx > 0:
            self.ball.vx = min(speed_cap, self.ball.vx * 1.04)
        else:
            self.ball.vx = max(-speed_cap, self.ball.vx * 1.04)

    def _after_point(self, player_scored):
        if player_scored:
            self.state.player_score += 1
        else:
            self.state.ai_score += 1

        if self.state.player_score >= self.winning_score:
            self.state.winner = "You"
            self.state.game_over = True
            return
        if self.state.ai_score >= self.winning_score:
            self.state.winner = "Computer"
            self.state.game_over = True
            return

        self.ball.reset(serve_to_left=not player_scored)
        center_y = (SCREEN_HEIGHT - PADDLE_HEIGHT) / 2
        self.player.y = center_y
        self.ai.y = center_y

    def _check_score(self):
        if self.ball.x + self.ball.width < 0:
            self._after_point(player_scored=False)
        elif self.ball.x > SCREEN_WIDTH:
            self._after_point(player_scored=True)

    def update(self):
        if not self.state.has_started or self.state.game_over:
            return

        self._update_player()
        self._update_ai()
        self.ball.update()
        self._handle_wall_bounce()
        self._handle_paddle_bounce(self.player, is_player=True)
        self._handle_paddle_bounce(self.ai, is_player=False)
        self._check_score()

    def _draw_midline(self):
        dash_h = 22
        gap = 14
        x = SCREEN_WIDTH // 2 - 2
        y = 0
        while y < SCREEN_HEIGHT:
            pygame.draw.rect(self.screen, MIDLINE, (x, y, 4, dash_h))
            y += dash_h + gap

    def _draw_overlay(self):
        score_text = self.font.render(
            f"{self.state.player_score}   {self.state.ai_score}",
            True,
            WHITE,
        )
        score_rect = score_text.get_rect(center=(SCREEN_WIDTH // 2, 56))
        self.screen.blit(score_text, score_rect)

        prompt = self.font_small.render("SPACE = raise paddle", True, WHITE)
        self.screen.blit(prompt, (26, 20))

        if not self.state.has_started:
            title = self.font.render("Neuro Pong", True, WHITE)
            subtitle = self.font_small.render("Press SPACE to start", True, WHITE)
            bci_hint = self.font_small.render("Use BCI or hold SPACE to fight gravity", True, WHITE)
            self.screen.blit(title, title.get_rect(center=(SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 - 34)))
            self.screen.blit(subtitle, subtitle.get_rect(center=(SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 + 12)))
            self.screen.blit(bci_hint, bci_hint.get_rect(center=(SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 + 50)))
            return

        if self.state.game_over:
            end_text = self.font.render(f"{self.state.winner} win!", True, WHITE)
            restart = self.font_small.render("Press SPACE to restart", True, WHITE)
            self.screen.blit(end_text, end_text.get_rect(center=(SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 - 10)))
            self.screen.blit(restart, restart.get_rect(center=(SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 + 30)))

    def draw(self):
        self.screen.fill(BG)
        self._draw_midline()
        self.player.draw(self.screen)
        self.ai.draw(self.screen)
        self.ball.draw(self.screen)
        self._draw_overlay()
        pygame.display.flip()

    def reset_game(self):
        self.state.reset()
        self._spawn_objects()

    def run(self):
        while True:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)


class EEGInterface:
    """Placeholder interface for future EEG integration."""

    def __init__(self):
        self.connected = False

    def connect(self):
        pass

    def get_gravity_state(self):
        return None

    def get_proportional_lift(self):
        return None


def main():
    game = GameManager()
    game.run()


if __name__ == "__main__":
    main()
