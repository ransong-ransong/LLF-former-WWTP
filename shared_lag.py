from torch import nn
from universal_lag_fredf import LagFeatureInteraction

class SharedLagInteraction(LagFeatureInteraction):
    def __init__(self, router):
        nn.Module.__init__(self)
        self.width = router.width
        self.channels = router.channels
        self.lag_hours = router.lag_hours
        self.register_buffer('targets', router.targets)
        self.register_buffer('aux', router.aux)
        # Index by original input channel, so the same physical variable shares
        # its score even when its position in the auxiliary list differs.
        self.bias = nn.Parameter(router.bias.new_zeros(self.channels, len(self.lag_hours)))
        self.projection = router.projection

    def scores(self, valid):
        return self.bias[self.aux].masked_fill(~valid[None, None, :], float('-inf'))

    def delta(self, query, values, valid):
        scores = self.scores(valid)
        weights = scores.flatten(-2).softmax(-1).reshape_as(scores)
        mixed = (weights[None, ..., None] * (values - query[:, :, None, None, :])).sum((2, 3))
        return self.projection(mixed)
