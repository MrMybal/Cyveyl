option(CYVEYL_TRACE "Instrument Cyveyl with CyInsightLib (one shared runtime per process)" OFF)

if(CYVEYL_TRACE AND NOT TARGET CyInsightLib::CyInsightLib)
    find_package(CyInsightLib 0.1.1 CONFIG QUIET)
    if(NOT TARGET CyInsightLib::CyInsightLib)
        include(FetchContent)
        FetchContent_Declare(CyInsightLib
            GIT_REPOSITORY https://github.com/MrMybal/CyInsightLib.git
            GIT_TAG bc844721f2c1be0d037cc506be4f7d0d921329a4 # v0.1.1
            GIT_SUBMODULES "")
        function(cyveyl_provide_cyinsightlib)
            set(BUILD_SHARED_LIBS ON)
            set(CYINSIGHTLIB_ENABLED ON)
            set(CYINSIGHTLIB_BUILD_TESTS OFF)
            set(CYINSIGHTLIB_BUILD_EXAMPLE OFF)
            set(CYINSIGHTLIB_BUILD_BENCHMARK OFF)
            # Cyveyl distributes a CMake SDK: install the common runtime's own export
            # alongside it so an instrumented static Cyveyl remains consumable.
            set(CYINSIGHTLIB_INSTALL ON)
            FetchContent_MakeAvailable(CyInsightLib)
        endfunction()
        cyveyl_provide_cyinsightlib()
    endif()
endif()

if(CYVEYL_TRACE)
    get_target_property(_cyveyl_trace_runtime_type CyInsightLib::CyInsightLib TYPE)
    if(NOT _cyveyl_trace_runtime_type STREQUAL "SHARED_LIBRARY")
        message(FATAL_ERROR "CYVEYL_TRACE requires one shared CyInsightLib runtime; install it with BUILD_SHARED_LIBS=ON")
    endif()
endif()

function(cyveyl_instrument_target target_name)
    target_compile_definitions(${target_name} PRIVATE CYVEYL_TRACE_ENABLED=$<BOOL:${CYVEYL_TRACE}>)
    if(CYVEYL_TRACE)
        target_link_libraries(${target_name} PRIVATE CyInsightLib::CyInsightLib)
    endif()
endfunction()

function(cyveyl_deploy_trace_runtime target_name)
    if(CYVEYL_TRACE AND WIN32)
        get_target_property(_cyveyl_trace_type CyInsightLib::CyInsightLib TYPE)
        if(_cyveyl_trace_type STREQUAL "SHARED_LIBRARY")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:CyInsightLib::CyInsightLib> $<TARGET_FILE_DIR:${target_name}>)
        endif()
    endif()
endfunction()
