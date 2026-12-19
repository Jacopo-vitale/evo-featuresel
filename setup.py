import os
import sys
import tempfile
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize


class OpenMPBuildExt(build_ext):
    """Compiler-aware build_ext supporting MSVC, GCC/Clang, and macOS fallback."""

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

    def build_extensions(self):
        ctype = self.compiler.compiler_type
        if ctype == "msvc":
            c_args, l_args = ["/O2", "/openmp"], []
        elif sys.platform == "darwin":
            if self._has_openmp_darwin():
                c_args, l_args = ["-O3", "-Xpreprocessor", "-fopenmp"], ["-lomp"]
            else:
                # ponytail: single-thread Cython fallback on macOS without Homebrew libomp
                c_args, l_args = ["-O3"], []
        else:
            c_args, l_args = ["-O3", "-fopenmp"], ["-fopenmp"]

        for ext in self.extensions:
            ext.extra_compile_args = list(c_args)
            ext.extra_link_args = list(l_args)
        super().build_extensions()


extensions = [
    Extension(
        "evo.core",
        ["evo/core.pyx"],
    )
]

setup(
    name="evo-featuresel",
    ext_modules=cythonize(extensions, language_level="3"),
    cmdclass={"build_ext": OpenMPBuildExt},
)
