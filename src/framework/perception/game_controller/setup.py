from setuptools import find_packages, setup

package_name = 'game_controller'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/launch.py']),
    ],
    install_requires=[
        'setuptools',
    ],
    zip_safe=True,
    maintainer='Cheng Cheng',
    maintainer_email='chengcheng@booster.tech',
    description='robocup game_controller',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'game_controller_node = game_controller.game_controller_node:main',
        ],
    },
)
