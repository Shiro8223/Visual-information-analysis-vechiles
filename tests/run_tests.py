"""Plain test runner, no pytest needed."""
import importlib.util
import pathlib
import sys
import time
import traceback

spec = importlib.util.spec_from_file_location('test_vsm', pathlib.Path(__file__).with_name('test_vsm.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tests = [(n, f) for n, f in vars(mod).items() if n.startswith('test_') and callable(f)]
failed = 0
for name, fn in tests:
    t = time.time()
    try:
        fn()
        print(f'PASS  {name}  ({time.time() - t:.1f}s)')
    except Exception:
        failed += 1
        print(f'FAIL  {name}')
        traceback.print_exc()
print(f'\n{len(tests) - failed} passed, {failed} failed')
sys.exit(1 if failed else 0)
