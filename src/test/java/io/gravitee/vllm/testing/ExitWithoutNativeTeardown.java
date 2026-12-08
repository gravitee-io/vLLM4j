/*
 * Copyright © 2015 The Gravitee team (http://gravitee.io)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.gravitee.vllm.testing;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.platform.launcher.TestExecutionListener;
import org.junit.platform.launcher.TestPlan;

/**
 * Ends a test JVM without the native teardown of the libraries the embedded
 * interpreter loaded.
 *
 * <p>The CPython interpreter is never finalized (see {@code PythonRuntime}),
 * so when the JVM exits, the C runtime still runs the static destructors of
 * MLX, Metal, torch and the rest while their state is live. On the CircleCI
 * macOS executor one of them crashes there: every test of the class has
 * passed and been reported, surefire's fork calls {@code System.exit(0)},
 * and the process still ends with a non-zero status, which surefire reports
 * as "Error occurred in starting fork".
 *
 * <p>Only where {@value #SWITCH} is {@code 1}, which the CircleCI macOS job
 * sets: everywhere else the JVM exits the usual way, so a teardown crash
 * still shows. Once the test plan has finished, a shutdown hook flushes the C
 * stdio buffers and calls {@code _exit(0)}, which skips that teardown. A test
 * that calls {@code System.exit} itself, before the plan finishes, still
 * exits the usual way. Registered through
 * {@code META-INF/services/org.junit.platform.launcher.TestExecutionListener},
 * so it covers every fork without any test opting in.
 *
 * <p>The trade-offs, accepted for that one job:
 * <ul>
 *   <li>a crash in that teardown no longer fails the build. It comes after
 *       the tests, so it says nothing about what they cover;
 *   <li>the status is always 0. Surefire's fork exits with 0 once it has
 *       reported its results, failed tests included, so only a status set by
 *       something else at that point would be lost;
 *   <li>shutdown hooks run concurrently, and {@code _exit} ends any that are
 *       still running.
 * </ul>
 *
 * @author GraviteeSource Team
 */
public final class ExitWithoutNativeTeardown implements TestExecutionListener {

  /** The environment variable that turns this on, with the value {@code 1}. */
  static final String SWITCH = "VLLM4J_TEST_SKIP_NATIVE_TEARDOWN";

  private static final AtomicBoolean HOOKED = new AtomicBoolean();
  private static volatile boolean planFinished;

  @Override
  public void testPlanExecutionStarted(TestPlan testPlan) {
    if (!"1".equals(System.getenv(SWITCH))) {
      return;
    }
    if (HOOKED.compareAndSet(false, true)) {
      Runtime.getRuntime().addShutdownHook(
        new Thread(
          ExitWithoutNativeTeardown::exitNow,
          "vllm4j-exit-without-native-teardown"
        )
      );
    }
  }

  @Override
  public void testPlanExecutionFinished(TestPlan testPlan) {
    planFinished = true;
  }

  private static void exitNow() {
    if (!planFinished) {
      return;
    }
    try {
      Linker linker = Linker.nativeLinker();
      var libc = linker.defaultLookup();
      MethodHandle fflush = linker.downcallHandle(
        libc.find("fflush").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS)
      );
      MethodHandle exit = linker.downcallHandle(
        libc.find("_exit").orElseThrow(),
        FunctionDescriptor.ofVoid(JAVA_INT)
      );
      // _exit drops what C stdio still buffers, Python's log lines included.
      int ignored = (int) fflush.invokeExact(MemorySegment.NULL);
      exit.invokeExact(0);
    } catch (Throwable e) {
      // Fall back to the ordinary exit rather than fail the shutdown.
      System.err.println("[vLLM4j] could not skip the native teardown: " + e);
    }
  }
}
