"""Compose independent RoboLab lab adapters with RC7's existing dispatch."""
from importlib import import_module
from types import SimpleNamespace


def install(router, enabled):
    previous = router.infer
    handlers = {}
    for key in enabled:
        # Each snapshot's install() writes the same _drawer_skip on refusal.
        # Bind them separately so only the selected adapter sees this owner.
        package = import_module("rc8_drawer_" + key)
        layer = SimpleNamespace(**vars(router))
        package.install(layer, enabled=(key,))
        prompt, = (p for p, k in package.PROMPTS.items() if k == key)
        if prompt in handlers or prompt in router.ROUTES:
            raise ValueError("Conflicting drawer instruction")
        handlers[prompt] = layer.infer

    def infer(owner, observation):
        if getattr(owner, "_lab_fallback", False) or getattr(owner, "_drawer_skip", False):
            return previous(owner, observation)
        active = getattr(owner, "_drawer_session", None)
        prompt = router.normalize(observation.get(router.keys.PROMPT, ""))
        if active is None:
            if (prompt not in handlers or getattr(owner, "_queries", 0)
                    or getattr(owner, "_standard", None) is not None
                    or getattr(owner, "_lab_operator", None) is not None
                    or getattr(owner, "_native_route", None) is not None):
                owner._drawer_skip = True
                return previous(owner, observation)
        try:
            if active is not None and prompt != active.prompt:
                raise ValueError("Instruction changed")
            run = handlers[prompt]
            pair = [observation[k] for k in router.CAMERAS]
            # RC7 recognizes Molmo on the shared drawer prompt. Its generic
            # room classifier can abstain on the bright RoboLab lab cameras.
            room = router.lab_repair.recorded_room([router.policy.rgb(v) for v in pair])
            if room and room[0] == "molmo":
                raise ValueError("Leave Molmo to RC7")
        except router.RECOVERABLE:
            owner._drawer_skip = True
            if active is not None:
                owner._lab_fallback = True
            return previous(owner, observation)
        # At startup the adapter requires two positive room matches, stereo
        # landmarks and home joints. During motion it checks both cameras
        # against the first pair. The moving arm crosses the startup crops.
        return run(owner, observation)

    router.infer = infer
