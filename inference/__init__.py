"""Hardware-independent core of the edge perception pipeline.

Nothing in this package imports ROS, CUDA or a camera driver at module scope,
so the admission policy, output contract, failure taxonomy and telemetry can
all be tested on a laptop with no accelerator. The ROS 2 nodes wrap this core,
and it doesn't depend on them.
"""

from .clock import monotonic, wall_clock_iso  # noqa: F401
from .record import Frame, PublishedResult, RawModelOutput  # noqa: F401
from .schema import Failure, validate  # noqa: F401
