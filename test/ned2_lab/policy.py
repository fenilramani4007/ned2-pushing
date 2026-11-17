"""Behaviour cloning: a small neural network (MLP) copies your demonstrations."""
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCALE = 100.0   # metres -> centimetres, keeps the targets near 1


def train(X, Y, seed=0):
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-4, learning_rate_init=1e-3,
                     max_iter=800, early_stopping=True, validation_fraction=0.15,
                     n_iter_no_change=40, random_state=seed))
    model.fit(X, Y * SCALE)
    return model


def act(model, obs):
    return model.predict(obs[None])[0] / SCALE


def save(model, filename):
    joblib.dump(model, filename)


def load(filename):
    return joblib.load(filename)
