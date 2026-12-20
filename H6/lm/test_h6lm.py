import torch
from h6lm_core import H6LM

def test_shape_and_fixed_state():
    m = H6LM(); x = torch.randint(0, 256, (2, 8))
    logits, h = m(x, return_state=True)
    assert logits.shape == (2, 8, 256)
    assert h.shape == (2, 128, 128)
    assert m.param_count() == 395392
    # no attention modules; state is fixed 128x128 regardless of sequence length
    assert not any('attn' in k.lower() for k in m.state_dict().keys())
    assert m.state_bytes() == 65536
    m.eval(); g = m.generate(b'Hydrogen ', n_bytes=8, seed=0); assert len(g) == 17
    print('OK', m.param_count(), m.state_bytes())

if __name__ == '__main__': test_shape_and_fixed_state()
