"""Experiment 5: cross-representation distillation into native VM actions."""

CONDITIONS = (
    "scratch", "static", "token", "latent", "latent_distill",
    "static_random", "static_shuffled", "token_shuffled",
)
PRIMARY_CONDITIONS = ("scratch", "static", "token", "latent", "latent_distill")
MODEL_NAMES = {
    "scratch": "A_scratch",
    "static": "B_static",
    "token": "C_token",
    "latent": "D_latent",
    "latent_distill": "E_latent_distill",
    "static_random": "control_static_random",
    "static_shuffled": "control_static_shuffled",
    "token_shuffled": "control_token_shuffled",
}
