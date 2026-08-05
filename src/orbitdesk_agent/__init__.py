"""A local-first support agent network for the fictional OrbitDesk product.

Public surface:

    from orbitdesk_agent import SupportAgent

    agent = SupportAgent()
    agent.warmup()
    state = agent.answer("Can a Viewer create an API credential?")
    print(state["response"])
"""

from .graph import SupportAgent, build_graph
from .state import SupportState, new_state

__all__ = ["SupportAgent", "build_graph", "SupportState", "new_state"]
__version__ = "1.0.0"
