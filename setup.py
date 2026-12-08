"""Build customization: ship the site-bootstrap ``.pth`` line.

setuptools has no pyproject-native way to place a ``.pth`` file at the
site-packages root: ``[tool.setuptools.data-files]`` entries always land
under ``<name>.data/data/<key>/`` and pip unpacks that category relative
to ``sys.prefix``, not to site-packages (verified with setuptools 79 /
wheel 0.48).  The standard mechanism is a ``build_py`` subclass that
copies the line into ``build_lib``'s root: ``install_lib`` and
``bdist_wheel`` then deliver it next to the installed package, which is
the location ``site.addsitedir`` scans.  Everything else about the build
stays in ``pyproject.toml``; only this cmdclass lives here.

The line's logic is ``training_musa_adaptor._site_bootstrap``; the source
file is ``src/training_musa_adaptor.pth`` (kept next to the package for
review; ``MANIFEST.in`` includes it in sdists).
"""

import os

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_HERE = os.path.dirname(os.path.abspath(__file__))
_PTH_SOURCE = os.path.join(_HERE, "src", "training_musa_adaptor.pth")
_PTH_NAME = "training_musa_adaptor.pth"


class build_py(_build_py):
    """Standard build plus the ``.pth`` line at the ``build_lib`` root."""

    def run(self) -> None:
        super().run()
        if not os.path.exists(_PTH_SOURCE):
            # A checkout or sdist without the line builds a wheel whose
            # environment translation silently never runs; fail loudly.
            raise FileNotFoundError(_PTH_SOURCE)
        self.copy_file(
            _PTH_SOURCE,
            os.path.join(self.build_lib, _PTH_NAME),
        )


setup(cmdclass={"build_py": build_py})
