import torch

from count_geotiff import starts, uncut


def test_tiles():
    for size in (500, 1008, 1009, 6087, 8200):
        s = starts(size, 1008, 256)
        assert s[0] == 0 and s[-1] == max(size - 1008, 0)
        assert all(0 < b - a <= 752 for a, b in zip(s, s[1:]))
        # every object up to 227 px is strictly inside at least one tile, or at the raster edge
        for a in range(0, max(size - 227, 1)):
            boxes = [(a - x, 5.0, a + 227 - x, 50.0, x) for x in s if a >= x and a + 227 <= x + 1008]
            assert size < 1008 or any(
                uncut(torch.tensor([b[:4]]), b[4], 0, 1008, 1008, size, 1008).item() for b in boxes
            )


def test_cut_box_is_dropped_only_at_inner_edges():
    box = torch.tensor([[0.0, 10.0, 50.0, 60.0]])
    assert uncut(box, 0, 0, 1008, 1008, 8200, 6087).item()
    assert not uncut(box, 752, 0, 1008, 1008, 8200, 6087).item()


if __name__ == "__main__":
    test_tiles()
    test_cut_box_is_dropped_only_at_inner_edges()
    print("ok")
