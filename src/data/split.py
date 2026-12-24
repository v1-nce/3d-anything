import random

HELD_OUT = 1000  # enough to keep luck in the average score to about 3% (1 / sqrt(1000))


def split_objects(paths):
    """Split objects into three groups that share nothing. The same list gives the same groups."""
    paths = random.Random(0).sample(sorted(paths), len(paths))
    return {
        "test": paths[:HELD_OUT],
        "validation": paths[HELD_OUT : 2 * HELD_OUT],
        "training": paths[2 * HELD_OUT :],
    }
