import os

from setuptools import setup

this_dir = os.path.dirname(os.path.abspath(__file__))

setup(
    name="hstu_attn",
    version="1.0+hstu_attn1.0-hpcc3.10.2.6",
    description="HSTU attention for generative recommendation (Mars HTHPCC port, hcTriton varlen kernels)",
    license="Apache-2.0",
    packages=["hstu_attn"],
    python_requires=">=3.10",
    install_requires=["torch", "triton"],
    zip_safe=False,
)