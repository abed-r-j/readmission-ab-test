"""Online serving: the two variant services, the experiment router and the exposure log.

Nothing is imported here on purpose: the router and the variant are separate processes, and
importing one must not pay for (or open the resources of) the other.
"""
