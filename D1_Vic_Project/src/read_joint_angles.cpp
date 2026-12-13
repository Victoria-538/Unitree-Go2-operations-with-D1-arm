#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/common/time/time_tool.hpp>

#include "msg/PubServoInfo_.hpp"
#include "msg/ArmString_.hpp"

#include <array>
#include <chrono>
#include <iostream>
#include <mutex>
#include <string>
#include <unistd.h>

#define TOPIC  "current_servo_angle"
#define TOPIC1 "rt/arm_Feedback"

using namespace unitree::robot;
using namespace unitree::common;

//Latest data written by DDS threads and read by main
std::mutex g_mutex;
std::array<double, 7> g_angles{};
bool g_have_angles = false;
std::chrono::steady_clock::time_point g_angles_time;
std::string g_feedback;

//Joint-angle feedback: store only, no printing
void Handler(const void *msg)
{
    const auto* pm =
        static_cast<const unitree_arm::msg::dds_::PubServoInfo_*>(msg);
    
    std::lock_guard<std::mutex> lock (g_mutex);
    g_angles = {
        static_cast<double>(pm->servo0_data_()),
        static_cast<double>(pm->servo1_data_()),
        static_cast<double>(pm->servo2_data_()),
        static_cast<double>(pm->servo3_data_()),
        static_cast<double>(pm->servo4_data_()),
        static_cast<double>(pm->servo5_data_()),
        static_cast<double>(pm->servo6_data_())
    };
    g_angles_time = std::chrono::steady_clock::now();
    g_have_angles = true;
}

//Arm status feedback: store only
void Handler1(const void* msg)
{
    const auto* pm =
        static_cast<const unitree_arm::msg::dds_::ArmString_*>(msg);

    std::lock_guard<std::mutex> lock (g_mutex);
    g_feedback = pm->data_();
}

int main()
{
    ChannelFactory::Instance()->Init(0);

    ChannelSubscriber<
        unitree_arm::msg::dds_::PubServoInfo_
    > angle_subscriber(TOPIC);
    angle_subscriber.InitChannel(Handler);

     ChannelSubscriber<
        unitree_arm::msg::dds_::ArmString_
    > feedback_subscriber(TOPIC1);
    feedback_subscriber.InitChannel(Handler1);

    std::cout <<"Ready. Enter - read joint angles, f - last arm feedback, q - quit"
              << std::endl;
    
    std::string line;
    while(std::getline(std::cin, line))
    {
        if (line == "q")
        {
            break;
        }

        std::lock_guard<std::mutex> lock(g_mutex);

        if (line == "f")
        {
            if(g_feedback.empty())
                std::cout <<"No arm feedback received yet." << std::endl;
            else
                std::cout << "Arm feedback: " <<g_feedback << std::endl;
        }
        else
        {
            if(!g_have_angles)
            {
                std::cout << "No joint angles received yet. Try again in a moment." << std::endl;
                continue;
            }

            double age = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - g_angles_time).count();
            
            std::cout << "Joint angles: ";
            for (int i =0; i < 7; i++)
            {
                std::cout << "servo" << i << "=" << g_angles[i] <<(i < 6 ? ", " : "" );
            }
            std::cout << " (" << age << " s ago)" <<std::endl;
        }
    }

    return 0;
}
