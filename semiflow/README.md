# semiflow

Local editable package for the semiflow refactor.

Typical usage:

```python
import semiflow as sf

sf.run(loss_tensor, semiring=sf.DefaultSemiring())
sf.run(loss_tensor, semiring=sf.MaxProductSemiring(), collect_local_grads=True)
```
