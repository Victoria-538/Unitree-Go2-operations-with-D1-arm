#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/common/time/time_tool.hpp>
#include "msg/ArmString_.hpp"

#include <iostream>
#include <cstdlib>
#include <sstream>
#include <iomanip>
#include <thread>
#include <chrono>

#define TOPIC "rt/arm_Command"

using namespace unitree::robot;
using namespace unitree::common;

int main(int argc, char* argv[])
{
	//Require 6 joint angles
	if (argc !=7)
	{
	  std::cout << "Usage: " << argv[0] << "J1 J2 J3 J4 J5 J6\n";
	  return 1;
	}

	//Read joint angles from command line
	double angle[6];
	for (int i = 0; i < 6; i++)
	{
	  angle[i] = std::stod(argv[i+1]);
	}

	//Initialise DDS
	ChannelFactory::Instance()->Init(0);
	ChannelPublisher<unitree_arm::msg::dds_::ArmString_> publisher(TOPIC);
        publisher.InitChannel();

	//Wait for DDS dicovery
	std::this_thread::sleep_for(std::chrono::seconds(1));

	//Construct command
	std::ostringstream json;
	json << std::fixed << std::setprecision(2);

	json << "{\"seq\":4,\"address\":1,\"funcode\":2,"
		 << "\"data\":{\"mode\":1,"
	     << "\"angle0\":" << angle[0] << ","
	     << "\"angle1\":" << angle[1] << ","
         << "\"angle2\":" << angle[2] << ","
         << "\"angle3\":" << angle[3] << ","
         << "\"angle4\":" << angle[4] << ","
         << "\"angle5\":" << angle[5] << ","
         << "\"angle6\":0}}";

	unitree_arm::msg::dds_::ArmString_ msg{};
	msg.data_() = json.str();

	publisher.Write(msg);

	//Let the message flush before exiting
	std::this_thread::sleep_for(std::chrono::milliseconds(500));

	std::cout << "Command sent:\n:" << json.str() << std::endl;
	
	return 0;
}
