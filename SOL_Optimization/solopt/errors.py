"""Lightweight public exceptions shared by offline data and optimization."""


class MissingResponses(RuntimeError):
    def __init__(self, codes):
        self.codes = tuple(sorted(set(codes)))
        super().__init__('Missing responses; candidate is unavailable: '+','.join(self.codes))
