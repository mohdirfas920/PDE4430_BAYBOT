cmake_minimum_required(VERSION 3.8)
project(baybot_gazebo)

find_package(ament_cmake REQUIRED)

# Nothing to compile: install the folders so ros2 launch and $(find ...) can locate them
install(DIRECTORY worlds config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
