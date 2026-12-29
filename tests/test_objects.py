from src.data.objects import split_objects


def test_groups_share_nothing_and_stay_the_same():
    paths = [str(number) for number in range(5000)]
    groups = split_objects(paths)

    assert [len(group) for group in groups.values()] == [1000, 1000, 3000]
    assert sorted(path for group in groups.values() for path in group) == sorted(paths)
    assert split_objects(paths[::-1]) == groups
