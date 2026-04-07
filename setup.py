from setuptools import setup, find_packages

setup(
    name="traffic-sign-recognition",
    version="0.1.0",
    description="End-to-end traffic sign classification for autonomous mobile robots",
    author="University of Bonn – Mobile Robotics",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "torchvision>=0.17.0",
        "numpy>=1.26.0",
        "scikit-learn>=1.4.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "PyYAML>=6.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0", "jupyter>=1.0.0"],
    },
)
