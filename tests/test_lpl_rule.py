import pytest
import torch
from torch import Tensor, nn

from neuroscience_project.lpl.rule import (
    TOY_VARIANCE_EPSILON,
    Ablation,
    LPLCoefficients,
    LPLConfig,
    TemporalTarget,
    contrastive_layer_loss,
    contrastive_layer_losses,
    decorrelation_loss,
    hebbian_variance_loss,
    layer_local_losses,
    layer_local_step,
    lpl_layer_loss,
    predictive_loss,
)

TERM_NAMES = ["predictive", "hebbian", "decorrelation"]


def _conv_blocks() -> nn.ModuleList:
    torch.manual_seed(0)
    return nn.ModuleList(
        [
            nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)),
            nn.Sequential(nn.Conv2d(4, 5, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)),
            nn.Sequential(nn.Conv2d(5, 6, 3, padding=1), nn.ReLU()),
        ]
    )


def _image_pair() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(1)
    images = torch.randn(16, 3, 8, 8, generator=generator)
    other_view = images + 0.3 * torch.randn(16, 3, 8, 8, generator=generator)
    return images, other_view


def _activity_pair() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(2)
    z_past = torch.randn(32, 5, generator=generator, dtype=torch.float64)
    z_now = z_past + 0.5 * torch.randn(32, 5, generator=generator, dtype=torch.float64)
    return z_past.requires_grad_(), z_now.requires_grad_()


def _block_gradients(block: nn.Module) -> list[Tensor | None]:
    return [parameter.grad for parameter in block.parameters()]


def _cloned_gradients(block: nn.Module) -> list[Tensor]:
    gradients = []
    for parameter in block.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad.clone())
    return gradients


def _official_hebbian_loss(a: Tensor) -> Tensor:
    # Copied from the official code, models/module.py `LPL.hebbian_loss` (no stale estimates).
    epsilon = 1e-4
    a_center = a.mean(dim=0).detach()
    variance = ((a - a_center) ** 2).sum(dim=0) / (a.shape[0] - 1)
    return -torch.log(variance + epsilon).mean()


def _official_decorr_loss(a: Tensor) -> Tensor:
    # Copied from the official code, models/module.py `LPL.decorr_loss`.
    a_center = a.mean(dim=0).detach()
    a_centered = a - a_center
    cov = torch.einsum("ij,ik->jk", a_centered, a_centered).fill_diagonal_(0) / (a.shape[0] - 1)
    return torch.sum(cov**2) / (cov.shape[0] ** 2 - cov.shape[0])


def test_deeper_layer_loss_sends_no_gradient_into_earlier_blocks() -> None:
    blocks = _conv_blocks()
    images, other_view = _image_pair()
    layer_losses = layer_local_losses(blocks, images, other_view, LPLConfig())
    layer_losses[2].total.backward()
    assert all(gradient is None for gradient in _block_gradients(blocks[0]))
    assert all(gradient is None for gradient in _block_gradients(blocks[1]))
    assert all(gradient is not None for gradient in _block_gradients(blocks[2]))


def test_each_block_gets_the_gradient_of_its_own_loss_alone() -> None:
    blocks = _conv_blocks()
    images, other_view = _image_pair()
    own_gradients = []
    for index, block in enumerate(blocks):
        blocks.zero_grad(set_to_none=True)
        layer_local_losses(blocks, images, other_view, LPLConfig())[index].total.backward()
        own_gradients.append(_cloned_gradients(block))
    blocks.zero_grad(set_to_none=True)
    layer_losses = layer_local_losses(blocks, images, other_view, LPLConfig())
    torch.stack([layer_loss.total for layer_loss in layer_losses]).sum().backward()
    for block, expected_gradients in zip(blocks, own_gradients, strict=True):
        for gradient, expected in zip(_block_gradients(block), expected_gradients, strict=True):
            assert gradient is not None
            torch.testing.assert_close(gradient, expected)


def _unweighted_terms(z_past: Tensor, z_now: Tensor) -> dict[str, Tensor]:
    hebbian_past = hebbian_variance_loss(z_past, 1e-4)
    hebbian_now = hebbian_variance_loss(z_now, 1e-4)
    return {
        "predictive": predictive_loss(z_past, z_now, TemporalTarget.SYMMETRIC_VIEWS),
        "hebbian": 0.5 * (hebbian_past + hebbian_now),
        "decorrelation": 0.5 * (decorrelation_loss(z_past) + decorrelation_loss(z_now)),
    }


def _weights_without(switched_off: str) -> dict[str, float]:
    weights = {"predictive": 1.0, "hebbian": 2.0, "decorrelation": 10.0}
    weights[switched_off] = 0.0
    return weights


@pytest.mark.parametrize("switched_off", TERM_NAMES)
def test_zero_coefficient_removes_its_term_from_the_loss(switched_off: str) -> None:
    z_past, z_now = _activity_pair()
    weights = _weights_without(switched_off)
    config = LPLConfig(coefficients=LPLCoefficients(**weights))
    layer_loss = lpl_layer_loss(z_past, z_now, config)
    unweighted_terms = _unweighted_terms(z_past, z_now)
    expected_total = sum(weights[name] * unweighted_terms[name] for name in TERM_NAMES)
    assert getattr(layer_loss, switched_off).item() == 0.0
    torch.testing.assert_close(layer_loss.total, expected_total)


@pytest.mark.parametrize("switched_off", TERM_NAMES)
def test_zero_coefficient_removes_its_term_from_the_gradient(switched_off: str) -> None:
    z_past, z_now = _activity_pair()
    weights = _weights_without(switched_off)
    config = LPLConfig(coefficients=LPLCoefficients(**weights))
    lpl_layer_loss(z_past, z_now, config).total.backward()
    assert z_now.grad is not None
    gradient_with_term_off = z_now.grad.clone()
    z_now.grad = None
    unweighted_terms = _unweighted_terms(z_past, z_now)
    remaining_names = [name for name in TERM_NAMES if name != switched_off]
    remaining_terms = [weights[name] * unweighted_terms[name] for name in remaining_names]
    torch.stack(remaining_terms).sum().backward()
    torch.testing.assert_close(gradient_with_term_off, z_now.grad)


def test_all_coefficients_zero_give_exactly_zero_loss() -> None:
    z_past, z_now = _activity_pair()
    config = LPLConfig(coefficients=LPLCoefficients(0.0, 0.0, 0.0))
    assert lpl_layer_loss(z_past, z_now, config).total.item() == 0.0


def test_single_neuron_loss_is_finite_with_decorrelation_off() -> None:
    generator = torch.Generator().manual_seed(3)
    z_past = torch.randn(200, 1, generator=generator)
    z_now = z_past + torch.randn(200, 1, generator=generator)
    config = LPLConfig(
        coefficients=LPLCoefficients(predictive=1.0, hebbian=1.0, decorrelation=0.0),
        target=TemporalTarget.STOP_GRADIENT_PAST,
        variance_epsilon=TOY_VARIANCE_EPSILON,
    )
    assert torch.isfinite(lpl_layer_loss(z_past, z_now, config).total)


def test_hebbian_term_pushes_small_output_variance_up() -> None:
    torch.manual_seed(4)
    layer = nn.Linear(6, 3)
    with torch.no_grad():
        layer.weight.mul_(1e-2)
    inputs = torch.randn(64, 6)
    variance_before = layer(inputs).var(dim=0).detach()
    optimizer = torch.optim.SGD(layer.parameters(), lr=1e-4)
    config = LPLConfig(coefficients=LPLCoefficients(predictive=0.0, hebbian=1.0, decorrelation=0.0))
    for _ in range(20):
        layer_local_step([layer], optimizer, inputs, inputs, config)
    variance_after = layer(inputs).var(dim=0).detach()
    assert torch.all(variance_after > 2 * variance_before)


def test_hebbian_gradient_is_stronger_for_the_smaller_variance_unit() -> None:
    generator = torch.Generator().manual_seed(5)
    unit_scales = torch.tensor([0.1, 1.0], dtype=torch.float64)
    z = (
        torch.randn(128, 2, generator=generator, dtype=torch.float64) * unit_scales
    ).requires_grad_()
    hebbian_variance_loss(z, epsilon=1e-4).backward()
    assert z.grad is not None
    gradient_norms = z.grad.norm(dim=0)
    assert gradient_norms[0] > 5 * gradient_norms[1]


def test_hebbian_loss_matches_the_official_code() -> None:
    z_past, _ = _activity_pair()
    torch.testing.assert_close(hebbian_variance_loss(z_past, 1e-4), _official_hebbian_loss(z_past))


def test_decorrelation_loss_matches_the_official_code() -> None:
    z_past, _ = _activity_pair()
    torch.testing.assert_close(decorrelation_loss(z_past), _official_decorr_loss(z_past))


def test_decorrelation_loss_is_zero_for_uncorrelated_units() -> None:
    orthogonal, _ = torch.linalg.qr(torch.randn(16, 3, dtype=torch.float64))
    centring = torch.eye(16, dtype=torch.float64) - 1.0 / 16
    centred_orthogonal, _ = torch.linalg.qr(centring @ orthogonal)
    z = centred_orthogonal * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64) + 5.0
    torch.testing.assert_close(decorrelation_loss(z), torch.zeros((), dtype=torch.float64))


def test_stop_gradient_target_sends_no_gradient_into_the_past() -> None:
    z_past, z_now = _activity_pair()
    config = LPLConfig(target=TemporalTarget.STOP_GRADIENT_PAST)
    lpl_layer_loss(z_past, z_now, config).total.backward()
    assert z_past.grad is None
    assert z_now.grad is not None


def test_symmetric_views_send_gradient_into_both_views() -> None:
    z_past, z_now = _activity_pair()
    config = LPLConfig(target=TemporalTarget.SYMMETRIC_VIEWS)
    lpl_layer_loss(z_past, z_now, config).total.backward()
    assert z_past.grad is not None
    assert z_now.grad is not None


def test_shuffled_positives_change_only_the_predictive_term() -> None:
    z_past, z_now = _activity_pair()
    permutation = torch.roll(torch.arange(z_now.shape[0]), 1)
    matched = lpl_layer_loss(z_past, z_now, LPLConfig())
    shuffled = lpl_layer_loss(z_past, z_now, LPLConfig(), positive_permutation=permutation)
    assert shuffled.predictive > 2 * matched.predictive
    torch.testing.assert_close(shuffled.hebbian, matched.hebbian)
    torch.testing.assert_close(shuffled.decorrelation, matched.decorrelation)


@pytest.mark.parametrize(
    ("ablation", "switched_off"),
    [
        (Ablation.PRED_OFF, "predictive"),
        (Ablation.HEBB_OFF, "hebbian"),
        (Ablation.DECORR_OFF, "decorrelation"),
    ],
)
def test_each_ablation_switches_off_exactly_its_term(ablation: Ablation, switched_off: str) -> None:
    full = Ablation.LPL.coefficients()
    ablated = ablation.coefficients()
    for name in TERM_NAMES:
        expected = 0.0 if name == switched_off else getattr(full, name)
        assert getattr(ablated, name) == expected


def test_full_lpl_uses_the_paper_coefficients() -> None:
    assert Ablation.LPL.coefficients() == LPLCoefficients(1.0, 1.0, 10.0)


def test_negative_coefficient_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        LPLCoefficients(predictive=-1.0)


def test_layer_local_step_updates_every_block() -> None:
    blocks = _conv_blocks()
    images, other_view = _image_pair()
    weights_before = [next(block.parameters()).detach().clone() for block in blocks]
    optimizer = torch.optim.Adam(blocks.parameters(), lr=1e-3)
    layer_values = layer_local_step(blocks, optimizer, images, other_view, LPLConfig())
    assert len(layer_values) == len(blocks)
    for block, weight_before in zip(blocks, weights_before, strict=True):
        assert not torch.equal(next(block.parameters()), weight_before)


def test_layer_local_losses_accept_a_one_shot_iterator_of_blocks() -> None:
    blocks = _conv_blocks()
    images, other_view = _image_pair()
    from_module_list = layer_local_losses(blocks, images, other_view, LPLConfig())
    from_iterator = layer_local_losses(iter(blocks), images, other_view, LPLConfig())
    assert len(from_iterator) == len(blocks)
    for expected, layer_loss in zip(from_module_list, from_iterator, strict=True):
        torch.testing.assert_close(layer_loss.total, expected.total)


def test_layer_local_step_rejects_all_zero_coefficients() -> None:
    blocks = _conv_blocks()
    images, other_view = _image_pair()
    optimizer = torch.optim.SGD(blocks.parameters(), lr=1e-3)
    config = LPLConfig(coefficients=LPLCoefficients(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="every LPL coefficient"):
        layer_local_step(blocks, optimizer, images, other_view, config)


def test_contrastive_loss_matches_the_official_cosine_objective() -> None:
    first = torch.tensor([[2.0, 0.0], [1.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
    second = torch.tensor([[0.0, 5.0], [0.0, 2.0], [-4.0, 4.0]], dtype=torch.float64)
    loss = contrastive_layer_loss(first, second)
    # Positive cosines: 0, 1/sqrt(2), 1/sqrt(2). The sums of squared cosines
    # across unordered negative pairs are 1 and 2, respectively.
    expected_pull = -(2 * 2**-0.5) / 3
    expected_push = 0.5 * (1 / 3 + 2 / 3)
    assert loss.predictive.item() == pytest.approx(expected_pull)
    assert loss.hebbian.item() == pytest.approx(expected_push)
    assert loss.decorrelation.item() == 0
    assert loss.total.item() == pytest.approx(expected_pull + expected_push)


def test_contrastive_final_block_loss_keeps_gradients_in_its_block() -> None:
    torch.manual_seed(0)
    blocks = nn.ModuleList([nn.Linear(3, 4), nn.Linear(4, 4)])
    projectors = nn.ModuleList([nn.Linear(4, 3), nn.Linear(4, 3)])
    views = (torch.randn(4, 3), torch.randn(4, 3))
    losses = contrastive_layer_losses(blocks, projectors, views)

    losses[-1].total.backward()

    assert all(gradient is None for gradient in _block_gradients(blocks[0]))
    assert all(gradient is None for gradient in _block_gradients(projectors[0]))
    for module in (blocks[1], projectors[1]):
        assert all(torch.count_nonzero(gradient) for gradient in _cloned_gradients(module))
