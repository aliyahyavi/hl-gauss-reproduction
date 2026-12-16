"""Install flax / optax / gymnax without breaking the GPU build of JAX.

Colab and Kaggle ship their own JAX + CUDA plugin. Upgrading JAX on top of it
can leave two incompatible CUDA plugins installed ("PJRT_Api already exists",
"Unable to initialize backend 'cuda'"). So:
  * if the preinstalled JAX already sees a GPU, keep that exact JAX version
    and only install the libraries that match it;
  * otherwise install a fresh GPU JAX.
Run it in a fresh runtime:  python scripts/setup_env.py
"""
import subprocess
import sys

# Pinned: Space Invaders scores differ between gymnax versions (see README).
GYMNAX = "gymnax==1.1.0"

PY = sys.executable


def run(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def probe(code):
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def fresh_install():
    run(f"{PY} -m pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt jax-cuda12-plugin jax-cuda12-pjrt",
        check=False)
    run(f'{PY} -m pip install -q -U "jax[cuda12]" flax optax {GYMNAX}')


# No GPU in this session at all? Then reinstalling JAX cannot help: stop with a clear message.
if subprocess.run("nvidia-smi -L", shell=True, capture_output=True).returncode != 0:
    sys.exit("This session has no GPU. Kaggle: Session options -> Accelerator 'GPU T4 x2', and stop any other "
             "GPU session first (only one can run at a time). Then restart the session and run this cell again.")

code, out, _ = probe("import jax, jaxlib; print(jax.__version__, jaxlib.__version__, jax.default_backend())")
found = out.splitlines()[-1].split() if code == 0 and out else None
print("preinstalled jax:", found)

if found and found[2] == "gpu":
    with open("/tmp/jax_pin.txt", "w") as f:
        f.write(f"jax=={found[0]}\njaxlib=={found[1]}\n")
    if run(f"{PY} -m pip install -q -U flax optax {GYMNAX} -c /tmp/jax_pin.txt", check=False) != 0:
        print("pinned install failed; doing a fresh GPU install")
        fresh_install()
else:
    fresh_install()

code, out, err = probe("import jax, flax, optax, gymnax; "
                       "from importlib.metadata import version; "
                       "print('jax', jax.__version__, '| flax', flax.__version__, '| gymnax', version('gymnax'), '|', jax.devices())")
print(out)
if code != 0 or ("cuda" not in out.lower() and "gpu" not in out.lower()):
    print(err[-3000:])
    sys.exit("JAX does not see the GPU: restart the runtime (Disconnect and delete runtime) and run again")
print("OK: JAX sees the GPU")

# The environment wrapper must keep gymnax's time limit (see tests/test_env.py).
import os  # noqa: E402
test = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "test_env.py")
if subprocess.run([PY, test]).returncode != 0:
    sys.exit("environment test failed: do not run the experiments")
