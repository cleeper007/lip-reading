#include <mach-o/dyld.h>
#include <unistd.h>
#include <libgen.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv){
    char path[PATH_MAX],resolved[PATH_MAX];
    uint32_t n=sizeof path;
    if(_NSGetExecutablePath(path,&n)||!realpath(path,resolved)||chdir(dirname(resolved))||chdir("../../.."))return 1;
    execl(".venv/bin/python",".venv/bin/python","studio.py",argc==2&&!strcmp(argv[1],"--test")?"--test":NULL,(char*)NULL);
    return 1;
}
