from setuptools import setup, find_packages

setup(
    name="person_tracker_pkg",
    version="1.0.0",
    author="AI TEAM",
    description="Person tracking with YOLOv11-pose - Just Works!",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
        "opencv-python>=4.5.0", 
        "ultralytics>=8.0.0",
        "torch>=2.0.0",
    ],
    include_package_data=True,
    package_data={
        'person_tracker': ['weights/*.engine', 'weights/*.pt'],
    },
)