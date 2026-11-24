import pytest
import torch

from reader import OutcomeSetReader


@pytest.fixture(params=['attention', 'cosine'])
def example(request):
    torch.manual_seed(101)
    model = OutcomeSetReader(text_dim=12, width=16, heads=4, local_rule=request.param)
    query = torch.randn(2, 3, 12)
    history = torch.randn(2, 4, 12)
    labels = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]])
    active = torch.tensor([[True, True, True, False], [False, False, False, False]])
    return model, query, history, labels, active


def test_support_order_does_not_matter(example):
    model, query, history, labels, active = example
    order = [3, 0, 2, 1]
    original = model(query, history, labels, active)
    shuffled = model(query, history[:, order], labels[:, order], active[:, order])
    torch.testing.assert_close(original, shuffled)


def test_ignores_padding_and_empty_support(example):
    model, query, history, labels, active = example
    original = model(query, history, labels, active)
    history[~active] = torch.nan
    labels[~active] = 500
    torch.testing.assert_close(original, model(query, history, labels, active))
    text_only = model(query, history, labels, active, calibrate=False)
    torch.testing.assert_close(original[1], text_only[1])
    torch.testing.assert_close(text_only, model(query, history[:, :0], labels[:, :0], active[:, :0]))


def test_association_changes_prediction_without_changing_pass_count(example):
    model, query, history, labels, active = example
    swap = labels[:, [1, 0, 2, 3]]
    torch.testing.assert_close(model(query, history, labels, active, use_local=False),
                               model(query, history, swap, active, use_local=False))
    assert not torch.allclose(model(query, history, labels, active), model(query, history, swap, active))


def test_query_and_support_encoder_receive_gradients(example):
    model, query, history, labels, active = example
    query.requires_grad_()
    history.requires_grad_()
    out = model(query, history, labels, active)
    out.square().mean().backward()
    assert query.grad.abs().sum() > 0
    assert history.grad[active].abs().sum() > 0
    assert history.grad[~active].abs().max() == 0
    if model.local_rule == 'attention':
        assert model.keys.weight.grad.abs().sum() > 0
