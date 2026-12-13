cmake_minimum_required(VERSION 3.5)
project(D1_Vic_Project)

SET(CMAKE_CXX_STANDARD 17)

include_directories(
    /usr/local/include
    /usr/local/include/ddscxx
    /usr/local/include/iceoryx/v2.0.2
)

link_directories(/usr/local/lib)

link_libraries(
    unitree_sdk2
    ddsc
    ddscxx
    rt
    pthread
)

add_executable(joint_angle_cli
    src/joint_angle_cli.cpp
    src/msg/ArmString_.cpp
)	

add_executable(read_joint_angles
    src/read_joint_angles.cpp
    src/msg/ArmString_.cpp
    src/msg/PubServoInfo_.cpp
    )
