import os
import sys
import tempfile
import warnings
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, CompileError, PlatformError

try:
    from Cython.Build import cythonize
except ImportError:
    cythonize = None


class OpenMPBuildExt(build_ext):
    """
    Compiler-aware build_ext supporting MSVC, GCC/Clang, macOS OpenMP probing,
    and automatic fallback to pure-NumPy (`evo/_core_fallback.py`) when no C compiler
    is available (unless EVO_REQUIRE_CYTHON=1 is set).
    """

    def _has_openmp_darwin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "omp_check.c")
            with open(src, "w", encoding="utf-8") as f:
                f.write("#include <omp.h>\nint main(void) { return omp_get_max_threads(); }\n")
            try:
                objs = self.compiler.compile([src], output_dir=tmpdir, extra_postargs=["-Xpreprocessor", "-fopenmp"])
                self.compiler.link_executable(objs, os.path.join(tmpdir, "omp_check"), extra_postargs=["-lomp"])
                return True
            except Exception:
                return False

    def run(self):
        try:
            super().run()
        except (CCompilerError, CompileError, PlatformError, OSError) as exc:
            if os.environ.get("EVO_REQUIRE_CYTHON") == "1":
                raise
            warnings.warn(
                f"Cython/C extension build failed ({exc}); installing pure-NumPy fallback (evo._core_fallback).",
                RuntimeWarning,
                stacklevel=2,
            )

    def build_extensions(self):
        ctype = self.compiler.compiler_type
        if ctype == "msvc":
            c_args, l_args = ["/O2", "/openmp"], []
        elif sys.platform == "darwin":
            if self._has_openmp_darwin():
                c_args, l_args = ["-O3", "-Xpreprocessor", "-fopenmp"], ["-lomp"]
            else:
                c_args, l_args = ["-O3"], []
        else:
            c_args, l_args = ["-O3", "-fopenmp"], ["-fopenmp"]

        for ext in self.extensions:
            ext.extra_compile_args = list(c_args)
            ext.extra_link_args = list(l_args)
        try:
            super().build_extensions()
        except (CCompilerError, CompileError, PlatformError, OSError) as exc:
            if os.environ.get("EVO_REQUIRE_CYTHON") == "1":
                raise
            warnings.warn(
                f"Cython/C extension compilation skipped ({exc}); using pure-NumPy fallback.",
                RuntimeWarning,
                stacklevel=2,
            )


ext_modules = []
if cythonize is not None and os.path.exists("evo/core.pyx"):
    ext_modules = cythonize(
        [Extension("evo.core", ["evo/core.pyx"], optional=True)],
        language_level="3",
    )

setup(
    name="evo-featuresel",
    ext_modules=ext_modules,
    cmdclass={"build_ext": OpenMPBuildExt},
)
