"""Optional learning-rate warm-up and regularization helpers."""
# Standard imports
import math


def linear_warmup_rate(target_rate, warmup_steps):
    """Yield one learning rate per training update, warming up to the target.

    Create this generator once and use next() for each training update.
    It counts the warmup steps, then keeps yielding the target rate for
    as long as training needs it. It does not change the optimizer itself.

    target_rate:
        The learning rate to reach and then keep. Must be positive and finite.

    warmup_steps:
        How many updates to take to reach target_rate.
        Use 0 to skip warmup and use target_rate immediately.
        Examples:
        - 100 means update 1 uses one hundredth of
            the target and update 100 reaches it.
        - 1,733 means update 1 uses 1/1,733 of
            the target and update 1,733 reaches it.

    Yields:
        The next update's learning rate, continuing at target_rate indefinitely.
    """
    if not math.isfinite(target_rate) or target_rate <= 0:
        raise ValueError("target_rate must be positive and finite")
    if not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")

    # Work our way up to full strength of the target rate over warmup_steps steps.
    for step in range(1, warmup_steps + 1):
        yield target_rate * (step / warmup_steps)

    # Keep yielding the target rate for as long as it is needed.
    while True:
        yield target_rate


def regularization_configuration(l2_strength=0.0, decoupled_weight_decay=0.0):
    """Check the regularization settings and return a description of them.

    This records the settings; it does not apply a penalty or change weights.

    l2_strength:
        The strength of the L2 penalty added to the training loss.
        The penalty is half this value times the sum of squared weights.
        Defaults to 0, which adds no L2 penalty. Must be finite and nonnegative.

    decoupled_weight_decay:
        The strength of weight decay applied separately by the optimizer.
        Defaults to 0, which applies no decoupled weight decay.
        Must be finite and nonnegative.

    Returns:
        A dictionary containing both strengths and the conventions used:
        trainable weights are penalized, biases are excluded, and validation
        loss is cross-entropy without an added regularization penalty.
    """
    for value in (l2_strength, decoupled_weight_decay):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Regularization strengths must be finite and nonnegative")
    configuration = {
        "l2_strength": l2_strength,
        "decoupled_weight_decay": decoupled_weight_decay,
        "l2_convention": "lambda/2 * sum(weight_squared)",
        "parameter_policy": "named weight tensors only; biases excluded",
        "validation_loss": "unpenalized_cross_entropy",
    }
    return configuration


def regularized_weights(model):
    """Select the model weights that are eligible for regularization.

    model:
        A PyTorch model. Selects parameters whose names end in "weight"
        and whose requires_grad flag is True. Biases and frozen parameters
        are left out.

    Returns:
        A list of the selected parameters, not copies of their values.
    """
    return [parameter for name, parameter in model.named_parameters()
            if name.endswith("weight") and parameter.requires_grad]


def explicit_l2_penalty(model, strength):
    """Calculate the L2 penalty to add to the training loss.

    Squares the selected weights, adds them together, and multiplies the
    total by half the strength. It does not change the weights itself.

    model:
        A PyTorch model. Uses the trainable weights selected by
        regularized_weights; biases and frozen parameters are excluded.

    strength:
        How strongly to penalize large weights. Use 0 for no penalty.
        This value is normally checked by regularization_configuration.

    Returns:
        A scalar tensor containing the penalty, connected to the weights
        so backpropagation can include it. If no weights are selected,
        returns numeric zero instead.
    """
    weights = regularized_weights(model)
    return .5 * strength * sum(parameter.square().sum() for parameter in weights)
