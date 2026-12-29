from setuptools import find_packages, setup
setup(name='bhuman_sim', version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/bhuman_sim']),
                  ('share/bhuman_sim', ['package.xml', 'LICENSE.bhuman'])],
      install_requires=['setuptools'], zip_safe=True,
      entry_points={'console_scripts': ['bhuman_sim_runner = bhuman_sim.node:main']})
