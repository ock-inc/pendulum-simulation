import math

from pendulum_simulation.system.single_pendulum import PendulumState
from pendulum_simulation.system.single_pendulum.properties import PendulumProperties

from ..scene.primitives import Circle, Line, Polyline, Text
from ..scene.scene import Scene, Viewport
from ..scene.style import Style
from .base import SceneMapper

PIVOT = (0.0, 0.0)


class PendulumMapper(SceneMapper[PendulumState]):
    """Draw a single pendulum: a rod from a fixed pivot to a bob, with a trail."""

    def __init__(self, properties: PendulumProperties, trail_length: int = 200):
        """Initialise the mapper.

        Args:
            properties: The pendulum being drawn, used for its length
            trail_length: How many past bob positions the trail keeps
        """
        self.length = properties.length
        self.trail_length = trail_length

    def build_scene(self) -> Scene:
        extent = 1.2 * self.length
        scene = Scene(Viewport(-extent, extent, -extent, extent))

        hanging = self._bob_position(0.0)

        scene.add(
            "trail",
            Polyline(
                capacity=self.trail_length,
                layer=0,
                style=Style(stroke="#888888", alpha=0.5),
            ),
        )
        scene.add(
            "rod",
            Line(p0=PIVOT, p1=hanging, layer=1, style=Style(line_width=2.0)),
        )
        scene.add(
            "pivot",
            Circle(
                center=PIVOT,
                radius=0.02 * self.length,
                layer=2,
                style=Style(fill="#000000"),
            ),
        )
        scene.add(
            "bob",
            Circle(
                center=hanging,
                radius=0.08 * self.length,
                layer=3,
                style=Style(fill="#3366cc"),
            ),
        )
        scene.add(
            "time",
            Text(
                position=(-0.95 * extent, 0.95 * extent),
                text="t = 0.00 s",
                align_h="left",
                align_v="top",
                layer=4,
            ),
        )

        return scene

    def update(self, scene: Scene, state: PendulumState, t: float):
        bob = self._bob_position(state.theta)

        scene.get("rod", Line).p1 = bob
        scene.get("bob", Circle).center = bob
        scene.get("trail", Polyline).push(bob)
        scene.get("time", Text).text = f"t = {t:.2f} s"

    def _bob_position(self, theta: float) -> tuple[float, float]:
        """Bob position for an angle anticlockwise from hanging straight down."""
        return (self.length * math.sin(theta), -self.length * math.cos(theta))
