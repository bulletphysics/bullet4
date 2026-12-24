// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_LOGGING_H
#define B4_LOGGING_H

#ifdef __cplusplus
extern "C"
{
#endif

///We add the do/while so that the statement "if (condition) b4_Printf("test"); else {...}" would fail
///You can also customize the message by uncommenting out a different line below
#define b4_Printf(...) b4_OutputPrintfVarArgsInternal(__VA_ARGS__)
	//#define b4_Printf(...) do {b4_OutputPrintfVarArgsInternal("b4_Printf[%s,%d]:",__FILE__,__LINE__);b4_OutputPrintfVarArgsInternal(__VA_ARGS__); } while(0)
	//#define b4_Printf b4_OutputPrintfVarArgsInternal
	//#define b4_Printf(...) printf(__VA_ARGS__)
	//#define b4_Printf(...)
#define b4_Warning(...) do{	b4_OutputWarningMessageVarArgsInternal("b4_Warning[%s,%d]:\n", __FILE__, __LINE__);b4_OutputWarningMessageVarArgsInternal(__VA_ARGS__);} while (0)
#define b4_Error(...)do	{b4_OutputErrorMessageVarArgsInternal("b4_Error[%s,%d]:\n", __FILE__, __LINE__);b4_OutputErrorMessageVarArgsInternal(__VA_ARGS__);} while (0)
#ifndef B4_NO_PROFILE

	void b4_EnterProfileZone(const char* name);
	void b4_LeaveProfileZone();
#ifdef __cplusplus

	class b4_ProfileZone
	{
	public:
		b4_ProfileZone(const char* name)
		{
			b4_EnterProfileZone(name);
		}

		~b4_ProfileZone()
		{
			b4_LeaveProfileZone();
		}
	};

#define B4_PROFILE(name) b4_ProfileZone __profile(name)
#endif

#else  //B4_NO_PROFILE

#define B4_PROFILE(name)
#define b4_StartProfile(a)
#define b4_StopProfile

#endif  //#ifndef B4_NO_PROFILE

	typedef void(b4_PrintfFunc)(const char* msg);
	typedef void(b4_WarningMessageFunc)(const char* msg);
	typedef void(b4_ErrorMessageFunc)(const char* msg);
	typedef void(b4_EnterProfileZoneFunc)(const char* msg);
	typedef void(b4_LeaveProfileZoneFunc)();

	///The developer can route b4_Printf output using their own implementation
	void b4_SetCustomPrintfFunc(b4_PrintfFunc* printfFunc);
	void b4_SetCustomWarningMessageFunc(b4_WarningMessageFunc* warningMsgFunc);
	void b4_SetCustomErrorMessageFunc(b4_ErrorMessageFunc* errorMsgFunc);

	///Set custom profile zone functions (zones can be nested)
	void b4_SetCustomEnterProfileZoneFunc(b4_EnterProfileZoneFunc* enterFunc);
	void b4_SetCustomLeaveProfileZoneFunc(b4_LeaveProfileZoneFunc* leaveFunc);
	int b4_HasCustomProfileZoneFunc();

	///Don't use those internal functions directly, use the b4_Printf or b4_SetCustomPrintfFunc instead (or warning/error version)
	void b4_OutputPrintfVarArgsInternal(const char* str, ...);
	void b4_OutputWarningMessageVarArgsInternal(const char* str, ...);
	void b4_OutputErrorMessageVarArgsInternal(const char* str, ...);

#ifdef __cplusplus
}
#endif

#endif  //B4_LOGGING_H