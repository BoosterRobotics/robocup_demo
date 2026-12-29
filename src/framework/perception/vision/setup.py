from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools', 'PyYAML>=6.0,<7.0'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='Vision node: object detection and field line detection',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'reference_vision_bridge = vision.reference_bridge:main',
            'vision_node = vision.vision_node:main',
            'obstacle_node = vision.obstacle_node:main',
        ],
    },
)
